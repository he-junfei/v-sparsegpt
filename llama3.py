import time
import torch
import torch.nn as nn
from smbpsgpt import *
from modelutils import *
from quant import *

try:
    import wandb
    has_wandb = True
except:
    has_wandb = False


def get_qwen2(model_name):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype='auto', trust_remote_code=True)
    model.seqlen = 2048   # 'Qwen2ForCausalLM' object has no attribute 'seqlen'
    return model


@torch.no_grad()
def qwen2_sequential(model, dataloader, dev):
    print("Starting...")

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers  # Qwen-2.0 的层次结构

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    model.model.norm = model.model.norm.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {"i": 0, "attention_mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs.get("attention_mask", None)

            # 捕获 RoPE 参数
            cache["position_embeddings"] = kwargs.get("position_embeddings", None)
            cache["position_ids"] = kwargs.get("position_ids", None)

            raise ValueError

    layers[0] = Catcher(layers[0])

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
    _move_internal_buffers_to_device(model, dev)

    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    model.model.norm = model.model.norm.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache["attention_mask"]

    print("Ready.")

    quantizers = {}
    for i in range(len(layers)):
        layer = layers[i].to(dev)
        full = find_layers(layer)

        if args.true_sequential:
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

            gpts = {}
            for name in subset:
                if (
                    not (args.minlayer <= i < args.maxlayer and args.prune_only in name)
                ) == (not args.invert):
                    continue
                gpts[name] = SparseGPT(subset[name])
                if args.wbits < 16:
                    gpts[name].quantizer = Quantizer()
                    gpts[name].quantizer.configure(
                        args.wbits, perchannel=True, sym=False, mse=False
                    )

            def add_batch(name):
                def tmp(_, inp, out):
                    gpts[name].add_batch(inp[0].data, out.data)

                return tmp

            handles = []
            for name in subset:
                handles.append(subset[name].register_forward_hook(add_batch(name)))

            for j in range(args.nsamples):
                batch_inp = inps[j].unsqueeze(0).to(dev)
                layer_kwargs = {}

                # attention_mask
                layer_kwargs["attention_mask"] = attention_mask.to(dev) if attention_mask is not None else None

                # 优先使用新 API: position_embeddings
                pos_emb = cache.get("position_embeddings", None)
                if pos_emb is not None:
                    layer_kwargs["position_embeddings"] = tuple(t.to(dev) for t in pos_emb)
                else:
                    # fallback 到旧 API
                    pos_ids = cache.get("position_ids", None)
                    if pos_ids is not None:
                        layer_kwargs["position_ids"] = pos_ids.to(dev)
                    else:
                        # 生成默认 position_ids
                        layer_kwargs["position_ids"] = torch.arange(model.seqlen, device=dev).unsqueeze(0)

                outs[j] = layer(batch_inp, **layer_kwargs)[0]

            for h in handles:
                h.remove()

            for name in subset:
                print(i, name)
                print("Pruning ...")
                sparsity = args.sparsity
                gpts[name].fasterprune(
                    sparsity,
                    prunen=args.prunen,
                    prunem=args.prunem,
                    percdamp=args.percdamp,
                    blocksize=args.blocksize,
                )
                gpts[name].free()

        for j in range(args.nsamples):
            batch_inp = inps[j].unsqueeze(0).to(dev)
            layer_kwargs = {}

            # attention_mask
            layer_kwargs["attention_mask"] = attention_mask.to(dev) if attention_mask is not None else None

            # 优先使用新 API: position_embeddings
            pos_emb = cache.get("position_embeddings", None)
            if pos_emb is not None:
                layer_kwargs["position_embeddings"] = tuple(t.to(dev) for t in pos_emb)
            else:
                # fallback 到旧 API
                pos_ids = cache.get("position_ids", None)
                if pos_ids is not None:
                    layer_kwargs["position_ids"] = pos_ids.to(dev)
                else:
                    # 生成默认 position_ids
                    layer_kwargs["position_ids"] = torch.arange(model.seqlen, device=dev).unsqueeze(0)

            outs[j] = layer(batch_inp, **layer_kwargs)[0]
        layers[i] = layer.cpu()
        del layer
        del gpts
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache

    return quantizers


@torch.no_grad()
def qwen2_eval(model, testenc, dev, dataset: str, log_wandb: bool = False):
    print("Evaluating ...")

    testenc = testenc.input_ids
    nsamples = testenc.numel() // model.seqlen

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers  # Qwen-2.0 的层次结构

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {"i": 0, "attention_mask": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs.get("attention_mask", None)

            # 捕获 RoPE 参数
            cache["position_embeddings"] = kwargs.get("position_embeddings", None)
            cache["position_ids"] = kwargs.get("position_ids", None)

            raise ValueError

    layers[0] = Catcher(layers[0])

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
    _move_internal_buffers_to_device(model, dev)

    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)].to(dev)
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache["attention_mask"]

    for i in range(len(layers)):
        print(i)
        layer = layers[i].to(dev)

        if args.gmp:
            subset = find_layers(layer)
            for name in subset:
                W = subset[name].weight.data
                thresh = torch.sort(torch.abs(W.flatten()))[0][
                    int(W.numel() * args.sparsity)
                ]
                W.data[torch.abs(W.data) <= thresh] = 0

        # for j in range(nsamples):
        #     outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]

        for j in range(nsamples):
            batch_inp = inps[j].unsqueeze(0).to(dev)
            layer_kwargs = {}

            # attention_mask
            layer_kwargs["attention_mask"] = attention_mask.to(dev) if attention_mask is not None else None

            # 优先使用新 API: position_embeddings
            pos_emb = cache.get("position_embeddings", None)
            if pos_emb is not None:
                layer_kwargs["position_embeddings"] = tuple(t.to(dev) for t in pos_emb)
            else:
                # fallback 到旧 API
                pos_ids = cache.get("position_ids", None)
                if pos_ids is not None:
                    layer_kwargs["position_ids"] = pos_ids.to(dev)
                else:
                    # 生成默认 position_ids
                    layer_kwargs["position_ids"] = torch.arange(model.seqlen, device=dev).unsqueeze(0)

            outs[j] = layer(batch_inp, **layer_kwargs)[0]

        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    if model.model.norm is not None:
        model.model.norm = model.model.norm.to(dev)
    model.lm_head = model.lm_head.to(dev)

    testenc = testenc.to(dev)
    nlls = []
    for i in range(nsamples):
        hidden_states = inps[i].unsqueeze(0)
        if model.model.norm is not None:
            hidden_states = model.model.norm(hidden_states)
        lm_logits = model.lm_head(hidden_states)
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)][:, 1:]
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        )
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print(f"Perplexity: {ppl.item():3f}")
    if log_wandb:
        wandb.log({f"{dataset}/perplexity": ppl.item()})

    model.config.use_cache = use_cache


if __name__ == "__main__":
    import argparse
    from datautils import *

    parser = argparse.ArgumentParser()

    parser.add_argument("model", type=str, help="Qwen2 model to load")
    parser.add_argument(
        "dataset",
        type=str,
        choices=["wikitext2", "ptb", "c4","clue"],
        help="Where to extract calibration data from.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for sampling the calibration data."
    )
    parser.add_argument(
        "--nsamples", type=int, default=128, help="Number of calibration data samples."
    )
    parser.add_argument(
        "--percdamp",
        type=float,
        default=0.01,
        help="Percent of the average Hessian diagonal to use for dampening.",
    )
    parser.add_argument("--sparsity", type=float, default=0, help="Target sparsity")
    parser.add_argument("--prunen", type=int, default=0, help="N for N:M pruning.")
    parser.add_argument("--prunem", type=int, default=0, help="M for N:M pruning.")
    parser.add_argument(
        "--blocksize",
        type=int,
        default=128,
        help="Blocksize to use for adaptive mask selection.",
    )
    parser.add_argument(
        "--gmp", action="store_true", help="Whether to run the GMP baseline."
    )
    parser.add_argument(
        "--wbits", type=int, default=16, help="Whether to quantize as well."
    )
    parser.add_argument(
        "--minlayer", type=int, default=-1, help="Prune all layers with id >= this."
    )
    parser.add_argument(
        "--maxlayer", type=int, default=1000, help="Prune all layers with id < this."
    )
    parser.add_argument(
        "--prune_only",
        type=str,
        default="",
        help="Prune only layers that contain this text.",
    )
    parser.add_argument("--invert", action="store_true", help="Invert subset.")
    parser.add_argument("--save", type=str, default="", help="Path to saved model.")
    parser.add_argument(
        "--true-sequential",
        action="store_true",
        help="Whether to run in true sequential model.",
    )
    parser.add_argument(
        "--log_wandb", action="store_true", help="Whether to log to wandb."
    )

    args = parser.parse_args()

    # init W&B logging
    if args.log_wandb:
        assert has_wandb, "wandb not installed try `pip install wandb`"
        wandb.init(config=args)
    print('load model...')
    model = get_qwen2(args.model)
    model.eval()

    print('get_loaders...')
    dataloader, testloader = get_loaders(
        args.dataset, nsamples=args.nsamples, seed=args.seed, model=args.model, seqlen=model.seqlen
    )
    print('get_loaders over...')
    if (args.sparsity or args.prunen) and not args.gmp:
        tick = time.time()
        qwen2_sequential(model, dataloader, DEV)
        for n, p in model.named_parameters():
            print(n, torch.mean((p == 0).float()))
            if 'down_proj' in n:
                break
        print(time.time() - tick)

    print('load 3 dataset...')
    for dataset in ["wikitext2"]:
        dataloader, testloader = get_loaders(
            dataset, nsamples=args.nsamples, seed=args.seed, model=args.model, seqlen=model.seqlen
        )
        print("Dataset:", dataset)
        qwen2_eval(model, testloader, DEV, dataset, args.log_wandb)

    if args.save:
        model.save_pretrained(args.save)
