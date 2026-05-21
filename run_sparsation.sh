#!/usr/bin/env bash
# 用法示例:
#   ./run_quantization.sh 0 1 2 3
# 参数为 GPU 的 ID 列表

# === 可根据需要修改的全局变量 ===
SPARSITY=0.5
PRUNEN=2
PRUNEM=4
TOTAL_LAYER_NUM=48 # qwen:7b->28 14b->48 32b->64 72b->80
SPLIT_DIR="split_qwen2_14b"
SAVE_DIR="qwen2_sparse_14b"
CONFIG_MODULE_PATH=None #/data/deepseek-models/Qwen3-235B-A22B/configuration_qwen3_moe.py # 如果不需要次参数，可以传入为空
MODELING_MODULE_PATH=None #/data/deepseek-models/Qwen3-235B-A22B/modeling_qwen3_moe.py # 同上
MODEL_TYPE="qwen2" # 需要传入的值为deepseek-v3或者deepseek-v2等

# 默认量化参数，可在此处调整或者通过环境变量传入
PERCDAMP=0.01
BLOCKSIZE=128
PRUNE_ONLY="prune_only"
INVERT="--invert"
TRUE_SEQUENTIAL="--true-sequential"

# =============================

GPUS=("$@")
NUM_GPUS=${#GPUS[@]}

if [ $NUM_GPUS -eq 0 ]; then
    echo "请至少指定一个GPU ID，例如: ./run_quantization.sh 0 1"
    exit 1
fi

# 捕获 SIGINT 信号（Ctrl+C），并杀掉该进程组中的所有子进程
trap "echo '检测到中断信号，终止所有任务...'; kill 0" SIGINT

# 计算每个GPU平均处理的层数
LAYERS_PER_GPU=$(( TOTAL_LAYER_NUM / NUM_GPUS ))
# 多余的层数分配给前几个GPU
REMAINDER=$(( TOTAL_LAYER_NUM % NUM_GPUS ))

start_layer=0

for (( i=0; i<NUM_GPUS; i++ )); do
    gpu=${GPUS[$i]}
    num_layers=$LAYERS_PER_GPU
    if [ $i -lt $REMAINDER ]; then
        num_layers=$(( num_layers + 1 ))
    fi
    end_layer=$(( start_layer + num_layers ))

    echo "GPU $gpu 处理层范围: [$start_layer, $end_layer)"

    CUDA_VISIBLE_DEVICES=$gpu python sparse_layers.py \
        --start_layer $start_layer \
        --end_layer $end_layer \
        --split_dir $SPLIT_DIR \
        --save_dir $SAVE_DIR \
        --config_module_path $CONFIG_MODULE_PATH \
        --modeling_module_path $MODELING_MODULE_PATH \
        --sparsity=$SPARSITY \
        --prunen=$PRUNEN \
        --prunem=$PRUNEM \
        --percdamp=$PERCDAMP \
        --blocksize $BLOCKSIZE \
        --percdamp $PERCDAMP \
        --model_type $MODEL_TYPE & # 这里需要有一个&符号

    start_layer=$end_layer # 这里为什么要start_layer=$end_layer紧接到--model_type $MODEL_TYPE后面不能空一行
done

# 等待所有子进程结束
wait
echo "全部任务处理完毕！"
