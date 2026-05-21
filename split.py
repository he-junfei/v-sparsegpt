import argparse
import random
import os
import logging
import torch
from tqdm import tqdm
from transformers import AutoTokenizer
from auto_sparsegpt import AutoGPTQForCausalLM, BaseSparseConfig
from utils import read_json_file, process_json_data_text
from datautils import get_loaders

def parse_args():
    parser = argparse.ArgumentParser(
        description="Split model layers and inputs for sparse inference"
    )
    parser.add_argument(
        "--model_path", type=str,
        default="/data/hefly/deepseek/models/DeepSeek-V2-Coder-236B/",
        help="Path to the pretrained model directory"
    )
    parser.add_argument(
        "--cal_dataset_name", type=str,
        default="./merged.json", # 这里不需要输入对应的合并json文件，直接输入数据集文件便可
        help="Path to the JSON calibration dataset file"
    )
    parser.add_argument(
        "--max_len", type=int, default=2048,
        help="Maximum sequence length for tokenization"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for shuffling data"
    )
    parser.add_argument(
        "--sample_size", type=int, default=128,
        help="Number of samples to use from the dataset"
    )
    parser.add_argument(
        "--save_dir", type=str, default="split_layers_236B",
        help="Directory to save split layers and inputs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Batch size for splitting and saving layers"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Logging setup
    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Sparse configuration
    # 修改或者去掉不必要的config
    sparse_config = BaseSparseConfig()

    # Load tokenizer and model
    model = AutoGPTQForCausalLM.from_pretrained(
        args.model_path,
        sparse_config,
        trust_remote_code=True
    )

    # load the dataset
    data,_=get_loaders(args.cal_dataset_name,nsamples=args.sample_size, seed=args.seed, seqlen=args.max_len, model=args.model_path)

    # Ensure save directory exists
    os.makedirs(args.save_dir, exist_ok=True)
    print('--------------------------------开始拆分--------------------------------')
    model.split_and_save_layers_and_inputs(
        data,
        args.save_dir,
        batch_size=args.batch_size
    )

if __name__ == '__main__':
    main()
