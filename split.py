from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import argparse

def get_device_map(device_type):
    if device_type == 'auto' or 'cuda' in device_type:
        return device_type
    if device_type == 'manual':
        new_device_map = {
            'model.decoder.embed_tokens': 3,
            'lm_head': 3,
            'model.decoder.embed_positions': 3,
            'model.decoder.final_layer_norm': 3,
            'model.decoder.layers.0': 3,
            'model.decoder.layers.1': 3,
            'model.decoder.layers.2': 3,
            'model.decoder.layers.3': 3,
            'model.decoder.layers.4': 3,
            'model.decoder.layers.5': 3,
            'model.decoder.layers.6': 3,
            'model.decoder.layers.7': 3,
            'model.decoder.layers.8': 3,
            'model.decoder.layers.9': 3,
            'model.decoder.layers.10': 3,
            'model.decoder.layers.11': 3,
            'model.decoder.layers.12': 3,
            'model.decoder.layers.13': 3,
            'model.decoder.layers.14': 3,
            'model.decoder.layers.15': 3,
            'model.decoder.layers.16': 3,
            'model.decoder.layers.17': 3,
            'model.decoder.layers.18': 2,
            'model.decoder.layers.19': 2,
            'model.decoder.layers.20': 2,
            'model.decoder.layers.21': 2,
            'model.decoder.layers.22': 2,
            'model.decoder.layers.23': 2,
            'model.decoder.layers.24': 2,
            'model.decoder.layers.25': 2,
            'model.decoder.layers.26': 2,
            'model.decoder.layers.27': 2,
            'model.decoder.layers.28': 2,
            'model.decoder.layers.29': 2,
            'model.decoder.layers.30': 2,
            'model.decoder.layers.31': 2,
            'model.decoder.layers.32': 2,
            'model.decoder.layers.33': 2,
            'model.decoder.layers.34': 2,
            'model.decoder.layers.35': 2,
            'model.decoder.layers.36': 2,
            'model.decoder.layers.37': 2,
            'model.decoder.layers.38': 2,
            'model.decoder.layers.39': 2,
            'model.decoder.layers.40': 2,
            'model.decoder.layers.41': 2,
            'model.decoder.layers.42': 2,
            'model.decoder.layers.43': 2,
            'model.decoder.layers.44': 2,
            'model.decoder.layers.45': 2,
            'model.decoder.layers.46': 2,
            'model.decoder.layers.47': 2,
        }
        return new_device_map
    raise NotImplementedError(f'No such device {device_type}')

def get_llm(model_name, cache_dir="llm_weights", device_map="auto"):
    model = AutoModelForCausalLM.from_pretrained(
        model_name, 
        torch_dtype='auto',
        cache_dir=cache_dir, 
        low_cpu_mem_usage=True, 
        device_map=device_map
    )

    model.seqlen = 2048
    return model


def main():
    # 使用 argparse 处理命令行参数
    parser = argparse.ArgumentParser(description="Split LLM model into layers")

    parser.add_argument('--model_path', type=str, required=True, help='Path to the model')
    parser.add_argument('--save_dir', type=str, required=True, help='Directory to save the split layers')
    parser.add_argument('--device_map', type=str, default='auto',
                        help='Device map for model loading, use string ("cuda", "auto") or "manual" for manual device mapping')
    parser.add_argument('--dev', type=str, default='cuda:0', help='Device to use for model inference')
    parser.add_argument('--nsamples', type=int, default=128, help='Number of samples for splitting')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for reproducibility')

    args = parser.parse_args()

    # 处理 device_map 参数
    device_map = get_device_map(args.device_map)

    # 使用 argparse 获取的其他参数
    model_path = args.model_path
    save_dir = args.save_dir
    dev = args.dev
    nsamples = args.nsamples
    seed = args.seed

    # 加载模型、tokenizer 和 config
    model = get_llm(model_path, device_map=device_map)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    config = AutoConfig.from_pretrained(model_path)

    # 根据路径选择不同的 split 方法
    if 'opt' in model_path:
        from prune_opt import split_into_layers
    else:
        from prune import split_into_layers

    # 调用 split_into_layers
    split_into_layers(model, tokenizer, dev, save_dir=save_dir, nsamples=nsamples, seed=seed)

    # 保存 tokenizer 和 config
    tokenizer.save_pretrained(save_dir)
    config.save_pretrained(save_dir)

if __name__ == '__main__':

    main()
