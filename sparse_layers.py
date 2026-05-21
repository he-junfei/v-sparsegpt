import argparse
import os
import sys
import torch
import pickle
import importlib.util
import yaml
from auto_sparsegpt import sparse_layer, BaseSparseConfig

def parse_args():
    parser = argparse.ArgumentParser(
        description="Quantize specified layers using GPTQ and save results"
    )
    parser.add_argument(
        "--start_layer", type=int, required=True,
        help="Index of the first layer to process (inclusive)"
    )
    parser.add_argument(
        "--end_layer", type=int, required=True,
        help="Index of the last layer to process (exclusive)"
    )
    parser.add_argument(
        "--split_dir", type=str,
        default="split_layers_236B",
        help="Directory containing split layer files and inputs"
    )
    parser.add_argument(
        "--save_dir", type=str,
        default="quantized_layers_deepseekv2_236B",
        help="Directory to save quantized layer outputs"
    )
    parser.add_argument(
        "--config_module_path", type=str,
        default="/data/hefly/deepseek/models/DeepSeek-V2-Coder-236B/configuration_deepseek.py",
        help="Path to configuration_deepseek.py"
    )
    parser.add_argument(
        "--modeling_module_path", type=str,
        default="/data/hefly/deepseek/models/DeepSeek-V2-Coder-236B/modeling_deepseek.py",
        help="Path to modeling_deepseek.py"
    )

    # Sparse defaults
    parser.add_argument("--true_sequential", action="store_true")
    parser.add_argument("--model_type", type=str, default='deepseek-v3')
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--prunen", type=int, default=0)
    parser.add_argument("--prunem", type=int, default=0)
    parser.add_argument("--percdamp", type=float, default=0.01)
    parser.add_argument("--blocksize", type=int, default=128)
    parser.add_argument("--invert", action="store_true")

    return parser.parse_args()

def load_module_from_path(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[module_name] = module
    return module


def main():
    args = parse_args()

    # Build base quantize config
    sparse_config = BaseSparseConfig(
        true_sequential=args.true_sequential,
        model_name_or_path=None,
        model_file_base_name="model",
        sparsity=args.sparsity,
        prunen=args.prunen,
        prunem=args.prunem,
        percdamp=args.percdamp,
        blocksize=args.blocksize,
        invert = args.invert
    )

    if args.model_type == "deepseek-v3" or args.model_type == "deepseek-v2":
        #Register custom modules for transformers imports
        load_module_from_path(
            'transformers_modules.configuration_deepseek',
            args.config_module_path
        )
        load_module_from_path(
            'transformers_modules.modeling_deepseek',
            args.modeling_module_path
        )

    os.makedirs(args.save_dir, exist_ok=True)

    for layer_num in range(args.start_layer, args.end_layer):
        # Load split layer and inputs
        layer_file = os.path.join(args.split_dir, f"layer_{layer_num:02d}")
        inputs_file = os.path.join(args.split_dir, f"layer_inputs_{layer_num:02d}")
        layer = torch.load(layer_file,weights_only=False)
        layer_inputs = torch.load(inputs_file)

        # Quantize # 这里需要添加两个参数split-save-dir和layer—index 这里的参数需要与_base.py中的参数位置一一对应
        layer= sparse_layer(
            layer, layer_inputs,args.split_dir,layer_num,
            sparse_config, # 稀疏的全部配置
            split_layer_path=args.split_dir,
            layer_num=layer_num
        )

        # Save
        torch.save(
            layer,
            os.path.join(args.save_dir, f"sparse_layer_{layer_num:02d}")
        )
        print(f"Layer {layer_num:02d} quantized and saved.")

if __name__ == '__main__':
    main()
