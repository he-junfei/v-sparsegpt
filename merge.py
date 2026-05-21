import argparse
import logging
import os
import torch
from transformers import AutoTokenizer
from auto_sparsegpt import AutoGPTQForCausalLM, BaseSparseConfig

def parse_args():
    parser = argparse.ArgumentParser(
        description="Quantize model layers and save a fully sparsed model"
    )
    parser.add_argument(
        "--pretrained_model_dir", type=str,
        default="/data/hefly/deepseek/models/DeepSeek-V2-Coder-236B/",
        help="Path to the original pretrained model directory"
    )
    parser.add_argument(
        "--sparsed_model_dir", type=str,
        default="/data/lyh/quant_models/DeepSeek-V2-Coder-236B-Parallel-GPTQ-Int2-INT3-INT4/",
        help="Directory to save the final sparsed model"
    )
    parser.add_argument(
        "--sparsed_layers_dir", type=str,
        default="sparsed_layers_deepseekv2_236B",
        help="Directory containing per-layer sparsed files"
    )
    parser.add_argument(
        "--total_layers", type=int, default=60,
        help="Total number of layers in the model"
    )
    parser.add_argument(
        "--device_map", type=str, default="auto",
        help="Device map for model loading"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Load and save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model_dir,
        use_fast=False
    )
    tokenizer.save_pretrained(args.sparsed_model_dir)

    # Build quantization config
    saparse_config = BaseSparseConfig(
        model_name_or_path=None,
        model_file_base_name="model"
    )

    # Load model
    model = AutoGPTQForCausalLM.from_pretrained(
        args.pretrained_model_dir,
        saparse_config,
        trust_remote_code=True,
        device_map=args.device_map
    )

    with torch.no_grad():
        for layer_idx in range(args.total_layers):
            print(f"Quantizing layer {layer_idx}")
            layer_file = os.path.join(
                args.sparsed_layers_dir,
                f"sparse_layer_{layer_idx:02d}"
            )

            layer = torch.load(layer_file,map_location='cpu', weights_only=False)

            # Assign sparsed layer
            model.model.model.layers[layer_idx] = layer
            del layer
            torch.cuda.empty_cache()

    # Finalize quantization and save
    model.save_pretrained(
        args.sparsed_model_dir,
        use_safetensors=True
    )

if __name__ == "__main__":
    main()
