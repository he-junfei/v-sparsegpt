import copy
import logging
import os
import pickle
from os.path import isdir, join
from typing import Dict, List, Optional, Union

import accelerate
import torch
import torch.nn as nn
import transformers
from accelerate.hooks import remove_hook_from_module
from safetensors import safe_open
from safetensors.torch import load_file as safe_load
from safetensors.torch import save_file as safe_save
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel
from transformers.modeling_utils import no_init_weights
from transformers.utils.generic import ContextManagers
from transformers.utils.hub import (
    CommitOperationAdd,
    PushToHubMixin,
    create_commit,
    create_repo,
)

from ..nn_modules._fused_base import FusedBaseAttentionModule, FusedBaseMLPModule
from ..nn_modules.qlinear import GeneralQuantLinear
from ..sparsation import SparseGPT, BaseSparseConfig, Quantizer
from ..sparsation.config import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_FORMAT_FIELD,
    QUANT_METHOD_FIELD,
    QUANTIZE_BLACK_LIST,
)
from ..utils.accelerate_utils import load_checkpoint_in_model
from ..utils.data_utils import collate_data
from ..utils.import_utils import (
    AUTOGPTQ_CUDA_AVAILABLE,
    EXLLAMA_KERNELS_AVAILABLE,
    EXLLAMAV2_KERNELS_AVAILABLE,
    MARLIN_AVAILABLE,
    QIGEN_AVAILABLE,
    TRITON_AVAILABLE,
    dynamically_import_QuantLinear,
)
from ..utils.marlin_utils import (
    _validate_marlin_compatibility,
    _validate_marlin_device_support,
    prepare_model_for_marlin_load,
)
from ._const import CPU, CUDA_0, SUPPORTED_MODELS
from ._utils import (
    autogptq_post_init,
    find_layers,
    get_checkpoints,
    get_device,
    get_module_by_name_prefix,
    get_module_by_name_suffix,
    make_quant,
    make_sure_no_tensor_in_meta_device,
    move_to_device,
    pack_from_tensors,
    pack_model,
    pack_layer,
    preprocess_checkpoint_qigen,
    simple_dispatch_model,
    unpack_awq,
)


logger = logging.getLogger(__name__)
handler = logging.StreamHandler()
formatter = logging.Formatter("%(levelname)s - %(message)s")
handler.setFormatter(formatter)
logger.propagate = False
logger.addHandler(handler)
logger.setLevel(logging.INFO)


def nested_move_to_device(v, device):
    if isinstance(v, torch.Tensor):
        return move_to_device(v, device)
    elif isinstance(v, (list, tuple)):
        return type(v)([nested_move_to_device(e, device) for e in v])
    else:
        return v


class BaseSparseGPTQForCausalLM(nn.Module, PushToHubMixin):
    layer_type: str = None
    layers_block_name: str = None
    outside_layer_modules: List[str] = None
    inside_layer_modules: List[List[str]] = None
    lm_head_name: str = "lm_head"

    fused_attn_module_type: Optional[FusedBaseAttentionModule] = None
    fused_mlp_module_type: Optional[FusedBaseMLPModule] = None

    def __init__(
        self,
        model: PreTrainedModel,
        is_triton_backend: bool = False,
        injected_fused_attention: bool = False,
        injected_fused_mlp: bool = False,
        trainable: bool = False,
    ):
        super().__init__()

        self.model = model
        self.model_type = self.model.config.model_type
        self.config = self.model.config

        self.is_triton_backend = is_triton_backend
        self.injected_fused_attention = injected_fused_attention
        self.injected_fused_mlp = injected_fused_mlp
        self.trainable = trainable


    @property
    def hf_device_map(self):
        return getattr(self.model, "hf_device_map", None)

    def _prepare_examples_for_sparsation(
        self,
        examples: List[Dict[str, Union[List[int], torch.LongTensor]]],
        batch_size: int = 1,
    ):
        def _convert_tensor_to_list(tensor):
            if isinstance(tensor, torch.Tensor):
                if len(tensor.shape) == 1:
                    tensor = tensor.unsqueeze(0)
                tensor = tensor.long()
                return tensor.cpu().numpy().tolist()
            return [tensor]

        new_examples = []
        for example in examples:
            input_ids = _convert_tensor_to_list(example["input_ids"])
            attention_mask = _convert_tensor_to_list(example["attention_mask"])
            if "labels" in example:
                labels = _convert_tensor_to_list(example["labels"])
            elif "label" in example:
                labels = _convert_tensor_to_list(example["label"])
            elif "label_ids" in example:
                labels = _convert_tensor_to_list(example["label_ids"])
            else:
                labels = copy.deepcopy(input_ids)
            new_examples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )
        pad_token_id = self.config.pad_token_id
        if not pad_token_id:
            pad_token_id = self.config.eos_token_id

        new_examples = [
            collate_data(new_examples[start : start + batch_size], pad_token_id)
            for start in range(0, len(new_examples), batch_size)
        ]
        for new_example in new_examples:
            del new_example["labels"]

        return new_examples

    @torch.inference_mode()
    def split_and_save_layers_and_inputs(
        self,
        examples: List[Dict[str, Union[List[int], torch.LongTensor]]],
        save_dir: str,
        batch_size: int = 1,
        use_triton: bool = False,
        cache_examples_on_gpu: bool = True,
    ):
        if use_triton and not TRITON_AVAILABLE:
            logger.warning("triton is not installed, reset use_triton to False")

        device_map = self.hf_device_map
        if device_map:
            for name, device in device_map.items():
                if device == "cpu":
                    logger.info(f"truly offloading {name} to cpu with hook.")
                    module = get_module_by_name_suffix(self.model, name)
                    remove_hook_from_module(module, recurse=True)
                    accelerate.cpu_offload_with_hook(module, CUDA_0)
        
        layer_inputs = []
        attention_masks = []
        position_ids = []
        layer_input_kwargs = []
        layer_outputs = []
        # 根据qwen3_moe模型的结构添加position_embeddings数据
        position_embeddings = []
        examples = self._prepare_examples_for_sparsation(examples, batch_size)

        def nested_move_to_device(v, device):
            if isinstance(v, torch.Tensor):
                return move_to_device(v, device)
            elif isinstance(v, (list, tuple)):
                return type(v)([nested_move_to_device(e, device) for e in v])
            else:
                return v

        class LayerHijacker(nn.Module):
            """hijack layer's forward pass to cache data"""

            def __init__(self, m, device):
                super().__init__()
                self.module = m
                self.data_device = device if cache_examples_on_gpu else CPU

            # 只需要获取整层的输入,不需要获取单层中的子层
            def forward(self, inp=None, **kwargs):
                if inp is None:  # some models use all key-value arguments in forward pass call
                    for kwarg_name in ["hidden_states"]:
                        if kwarg_name in kwargs:
                            inp = kwargs[kwarg_name]
                            break
                layer_inputs.append(move_to_device(inp, self.data_device))

                if kwargs["attention_mask"] is not None:
                    attention_masks.append(kwargs["attention_mask"].to(self.data_device))
                else:
                    attention_masks.append(None)

                # "position_embeddings"需要单独判断，因为是一个keyword
                if kwargs["position_embeddings"] is not None:
                    tmp_position_embedding= tuple(d.to(self.data_device) for d in kwargs["position_embeddings"])
                    position_embeddings.append(tmp_position_embedding)

                pos_ids = kwargs.get("position_ids", None)
                if pos_ids is not None:
                    position_ids.append(move_to_device(pos_ids, self.data_device))
                

                one_kwargs = {}

                for (
                    k,
                    v,
                ) in kwargs.items():  # make sure other arguments also be captured
                    if k not in ["hidden_states", "attention_mask", "position_ids","position_embeddings"]:
                        one_kwargs[k] = nested_move_to_device(v, self.data_device)
                layer_input_kwargs.append(one_kwargs)
                raise ValueError

        self.model.config.use_cache = False

        num_batches = len(examples)
        layers = get_module_by_name_prefix(self.model, self.layers_block_name)

        force_layer_back_to_cpu = False
        if get_device(layers[0]) == CPU:
            layers[0] = layers[0].to(CUDA_0)
            force_layer_back_to_cpu = True

        cur_layer_device = get_device(layers[0])
        ori_outside_layer_module_devices = {}
        for module_name in self.outside_layer_modules:
            module = get_module_by_name_prefix(self.model, module_name)

            if module is None:
                continue

            ori_outside_layer_module_devices[module_name] = get_device(module)
            if module is not None:
                move_to_device(module, cur_layer_device)

        # get inputs for first layer
        layers[0] = LayerHijacker(layers[0], cur_layer_device)

        # --- NEW: ensure any RoPE / freq / cached tensors in model modules moved to cur_layer_device ---
        def _move_internal_buffers_to_device(model, device):
            moved = []
            for module in model.modules():
                # common names used in rotary embedding implementations
                for attr_name in ("inv_freq", "freqs", "cos_cached", "sin_cached", "cos", "sin", "rotary_emb"):
                    if hasattr(module, attr_name):
                        attr = getattr(module, attr_name)
                        # if it's a tensor, move it; if it's an object with tensors, try attributes
                        if isinstance(attr, torch.Tensor):
                            try:
                                setattr(module, attr_name, attr.to(device))
                                moved.append((module, attr_name))
                            except Exception:
                                pass
                        else:
                            # some implementations store tensors inside a submodule like rotary_emb.inv_freq
                            # try to move common known nested attributes
                            if hasattr(attr, "inv_freq"):
                                try:
                                    attr.inv_freq = attr.inv_freq.to(device)
                                    moved.append((module, f"{attr_name}.inv_freq"))
                                except Exception:
                                    pass
                            if hasattr(attr, "cos_cached"):
                                try:
                                    attr.cos_cached = attr.cos_cached.to(device)
                                    moved.append((module, f"{attr_name}.cos_cached"))
                                except Exception:
                                    pass
                            if hasattr(attr, "sin_cached"):
                                try:
                                    attr.sin_cached = attr.sin_cached.to(device)
                                    moved.append((module, f"{attr_name}.sin_cached"))
                                except Exception:
                                    pass
            # Optional debug:
            # print("Moved internal buffers:", moved)

        # Call it once before any forward pass that mixes CPU/GPU tensors
        _move_internal_buffers_to_device(self.model, cur_layer_device)

        for example in examples:
            for k, v in example.items():
                if len(v.shape) == 1:
                    v = v.unsqueeze(0)
                example[k] = move_to_device(v, cur_layer_device)
            try:
                self.model(**example)
            except ValueError:
                pass
        layers[0] = layers[0].module

        move_to_device(layers[0], CPU if force_layer_back_to_cpu else cur_layer_device)
        for module_name in self.outside_layer_modules:
            module = get_module_by_name_prefix(self.model, module_name)
            if module is not None:
                move_to_device(module, ori_outside_layer_module_devices[module_name])

        torch.cuda.empty_cache()

        torch.save(attention_masks, os.path.join(save_dir, 'attention_masks')) # 单独保存attention_masks
        torch.save(position_embeddings, os.path.join(save_dir, 'position_embeddings')) # 单独保存attention_masks

        #input('attention mask saved, press any key to continue:')
        for i in range(len(layers)):
            logger.info(f"Start saving layer {i + 1}/{len(layers)}")
            layer = layers[i]
            force_layer_back_to_cpu = False
            if get_device(layer) == CPU:
                move_to_device(layer, CUDA_0)
                force_layer_back_to_cpu = True
            cur_layer_device = get_device(layer)

            # save layer
            torch.save(layer, os.path.join(save_dir, f'layer_{str(i).zfill(2)}'))

            # save inputs
            layer_inputs_cpu = [inputs.cpu().detach() for inputs in layer_inputs]

            torch.save(layer_inputs_cpu, os.path.join(save_dir, f'layer_inputs_{str(i).zfill(2)}'))

            for j in range(num_batches):
                layer_input = move_to_device(layer_inputs[j], cur_layer_device)
                layer_attention_mask = move_to_device(attention_masks[j], cur_layer_device)
                additional_layer_inputs = {"attention_mask": layer_attention_mask}
                layer_position_ids = None if not position_ids else move_to_device(position_ids[j], cur_layer_device)
                ## 读取position_embeddings，且position_embeddings是元组
                layer_position_embeddings = None if not position_embeddings else tuple(move_to_device(d, cur_layer_device) for d in position_embeddings[j])

                if layer_position_ids is not None:
                    additional_layer_inputs["position_ids"] = layer_position_ids

                if layer_position_embeddings is not None:
                   additional_layer_inputs["position_embeddings"] = layer_position_embeddings

                for k, v in layer_input_kwargs[j].items():
                    additional_layer_inputs[k] = nested_move_to_device(v, cur_layer_device)

                layer_output = move_to_device(
                    layer(layer_input, **additional_layer_inputs)[0],
                    cur_layer_device if cache_examples_on_gpu else CPU,
                )
                layer_outputs.append(layer_output)

            layers[i] = move_to_device(layer, CPU if force_layer_back_to_cpu else cur_layer_device)
            del layer
            del layer_inputs
            layer_inputs, layer_outputs = layer_outputs, [] # 上层输出结果传入下一层
            torch.cuda.empty_cache()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        quantize_config: BaseSparseConfig,
        max_memory: Optional[dict] = None,
        trust_remote_code: bool = False,
        torch_dtype: torch.dtype = torch.float16,
        **model_init_kwargs,
    ):
        """load un-quantized pretrained model to cpu"""

        if not torch.cuda.is_available():
            raise EnvironmentError("Load pretrained model to do quantization requires CUDA available.")

        def skip(*args, **kwargs):
            pass

        torch.nn.init.kaiming_uniform_ = skip
        torch.nn.init.uniform_ = skip
        torch.nn.init.normal_ = skip

        # Parameters related to loading from Hugging Face Hub
        cache_dir = model_init_kwargs.pop("cache_dir", None)
        force_download = model_init_kwargs.pop("force_download", False)
        resume_download = model_init_kwargs.pop("resume_download", False)
        proxies = model_init_kwargs.pop("proxies", None)
        local_files_only = model_init_kwargs.pop("local_files_only", False)
        use_auth_token = model_init_kwargs.pop("use_auth_token", None)
        revision = model_init_kwargs.pop("revision", None)
        subfolder = model_init_kwargs.pop("subfolder", "")
        commit_hash = model_init_kwargs.pop("_commit_hash", None)

        cached_file_kwargs = {
            "cache_dir": cache_dir,
            "force_download": force_download,
            "proxies": proxies,
            "resume_download": resume_download,
            "local_files_only": local_files_only,
            "use_auth_token": use_auth_token,
            "revision": revision,
            "subfolder": subfolder,
            "_commit_hash": commit_hash,
        }

        config = AutoConfig.from_pretrained(
            pretrained_model_name_or_path, trust_remote_code=True, **cached_file_kwargs
        )
        if config.model_type not in SUPPORTED_MODELS:
            raise TypeError(f"{config.model_type} isn't supported yet.")

        # enforce some values despite user specified
        model_init_kwargs["torch_dtype"] = torch_dtype
        model_init_kwargs["trust_remote_code"] = trust_remote_code
        if max_memory:
            if "disk" in max_memory:
                raise NotImplementedError("disk offload not support yet.")
            with accelerate.init_empty_weights():
                model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
            model.tie_weights()

            max_memory = accelerate.utils.get_balanced_memory(
                model,
                max_memory=max_memory,
                no_split_module_classes=[cls.layer_type],
                dtype=model_init_kwargs["torch_dtype"],
                low_zero=False,
            )
            model_init_kwargs["device_map"] = accelerate.infer_auto_device_map(
                model,
                max_memory=max_memory,
                no_split_module_classes=[cls.layer_type],
                dtype=model_init_kwargs["torch_dtype"],
            )
            model_init_kwargs["low_cpu_mem_usage"] = True

            del model
        else:
            model_init_kwargs["device_map"] = None
            model_init_kwargs["low_cpu_mem_usage"] = False

        torch.cuda.empty_cache()

        merged_kwargs = {**model_init_kwargs, **cached_file_kwargs}

        if hasattr(config, 'q_dim') and hasattr(config, 'Slice'):
            print('config.Slice, config.q_dim:', config.Slice, config.q_dim)

        else:
            model = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path, **merged_kwargs)

        model_config = model.config.to_dict()
        seq_len_keys = ["max_position_embeddings", "seq_length", "n_positions"]
        if any(k in model_config for k in seq_len_keys):
            for key in seq_len_keys:
                if key in model_config:
                    model.seqlen = model_config[key]
                    break
        else:
            logger.warning("can't get model's sequence length from model config, will set to 4096.")
            model.seqlen = 4096
        model.eval()
        return cls(model, False, quantize_config)

    def save_pretrained(
        self,
        save_dir: str,
        use_safetensors: bool = True,
        safetensors_metadata: Optional[Dict[str, str]] = None,
        **kwargs,
    ):
        """alias of save_quantized"""
        logger.warning("you are using save_pretrained, which will re-direct to save_quantized.")
        self.model.save_pretrained(save_dir, use_safetensors, safetensors_metadata)
    

    @property
    def device(self):
        if not self.hf_device_map:
            return self.model.device
        else:
            device = [d for d in self.hf_device_map.values() if d not in {"disk"}][0]
            return torch.device(device)

    def to(self, device: Union[str, torch.device]):
        self.model.to(device)
        return self

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def generate(self, **kwargs):
        """shortcut for model.generate"""
        with torch.inference_mode(), torch.amp.autocast(device_type=self.device.type):
            return self.model.generate(**kwargs)

    def prepare_inputs_for_generation(self, *args, **kwargs):
        """shortcut for model.prepare_inputs_for_generation"""
        return self.model.prepare_inputs_for_generation(*args, **kwargs)


@torch.inference_mode()
def sparse_layer(
    layer,
    inputs,
    save_dir: str,
    layer_index:int,
    sparse_config,
    layer_num: int = 0,
    inside_layer_modules_attn: List=None,
    inside_layer_modules_mlp_up: List=None,
    inside_layer_modules_mlp_down: List=None, 
    split_layer_path: str=None,
    use_triton: bool = False,
    use_cuda_fp16: bool = True,
    autotune_warmup_after_quantized: bool = False,
    attn_bits = None,
    mlp_bits_up = None,
    mlp_bits_down = None,
    cache_examples_on_gpu: bool = True,
):
    if use_triton and not TRITON_AVAILABLE:
        logger.warning("triton is not installed, reset use_triton to False")
        use_triton = False

    layer_inputs = inputs
    layer_inputs = [[layer_input] for layer_input in layer_inputs]
    layers_block_name = 'model.layers'
    attention_masks = []
    position_embeddings = []
    position_ids = []

    def nested_move_to_device(v, device):
        if isinstance(v, torch.Tensor):
            return move_to_device(v, device)
        elif isinstance(v, (list, tuple)):
            return type(v)([nested_move_to_device(e, device) for e in v])
        else:
            return v

    num_batches = len(layer_inputs)

    force_layer_back_to_cpu = False
    if get_device(layer) == CPU:
        layer = layer.to(CUDA_0)
        force_layer_back_to_cpu = True


    torch.cuda.empty_cache()
    logger.info(f"Start quantizing layer {layer_num}")
    force_layer_back_to_cpu = False
    if get_device(layer) == CPU:
        move_to_device(layer, CUDA_0)
        force_layer_back_to_cpu = True
    cur_layer_device = get_device(layer)

    # attention_masks.append(None)
    attention_masks = torch.load(f'{split_layer_path}/attention_masks')
    position_embeddings = torch.load(f'{split_layer_path}/position_embeddings')
    layer_input_kwargs = [{'past_key_value': None, 'output_attentions': False, 'use_cache': False}] * num_batches

    full = find_layers(layer) # 遍历层内部的子层

    if sparse_config.true_sequential:
        sequential = [
            ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            ["self_attn.o_proj"],
            ["mlp.up_proj", "mlp.gate_proj"],
            ["mlp.down_proj"],
        ]
    else:
        sequential = [list(full.keys())]

    for names in sequential:
        subset = {n: full[n] for n in names}
        sparser = {}

        for name in subset:
            sparser[name] = SparseGPT(subset[name])
                    
        def add_batch(name):
            def tmp(_, inp, out):
                sparser[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in subset: # 注册钩子函数
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(num_batches): 
            layer_input = []
            for k, layer_inp in enumerate(layer_inputs[j]):
                layer_input.append(move_to_device(layer_inp, cur_layer_device))

            layer_attention_mask = move_to_device(attention_masks[j], cur_layer_device)
            layer_position_embeddings = tuple(move_to_device(d, cur_layer_device) for d in position_embeddings[j])

            additional_layer_inputs = {"attention_mask": layer_attention_mask}
            additional_layer_inputs["position_embeddings"]=layer_position_embeddings

            layer_position_ids = (
                None if not position_ids else move_to_device(position_ids[j], cur_layer_device)
            )
            if layer_position_ids is not None:
                additional_layer_inputs["position_ids"] = layer_position_ids

            for k, v in layer_input_kwargs[j].items():
                additional_layer_inputs[k] = nested_move_to_device(v, cur_layer_device)
            layer(*layer_input, **additional_layer_inputs)
        for h in handles:
            h.remove()

        for name in subset:
            print(name)
            print("Pruning ...")
            sparsity = sparse_config.sparsity
            sparser[name].fasterprune(
                sparsity,
                prunen=sparse_config.prunen,
                prunem=sparse_config.prunem,
                percdamp=sparse_config.percdamp,
                blocksize=sparse_config.blocksize,
            )
            sparser[name].free()

    del sparser
    torch.cuda.empty_cache()

    return layer


__all__ = ["BaseSparseGPTQForCausalLM", "sparse_layer"]
