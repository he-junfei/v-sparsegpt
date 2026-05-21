# 导入所需的库
from transformers import AutoTokenizer, AutoModelForCausalLM  # 导入 Hugging Face 的分词器和因果语言模型
import torch  # 导入 PyTorch 库
import gc  # 导入垃圾回收模块
import inspect  # 导入 inspect 模块，用于检查对象属性
import logging  # 导入日志记录模块
import pathlib  # 导入 pathlib 模块用于路径操作

def get_device_map(num_gpus, num_layers):
    """
    根据 GPU 数量和模型层数，生成每层分配到不同 GPU 的映射关系。
    考虑 embed_tokens 和 lm_head 也作为一层处理。
    """
    # 计算每个 GPU 分配的层数（将 embed_tokens 和 lm_head 也算入总层数）
    per_gpu_layers = (num_layers + 2) / num_gpus

    # 初始化设备映射字典
    # 先固定 embed_tokens 分配到 GPU 0，模型标准化层（norm）和 lm_head 分配到最后一个 GPU 上
    device_map = {
        'model.embed_tokens': 0,
        'model.norm': num_gpus - 1,
        'lm_head': num_gpus - 1
    }

    used = 1  # 当前 GPU 上已分配的层数（刚刚固定了一个 layer）
    gpu_target = 0  # 开始分配的 GPU 编号
    # 遍历每个 transformer 层，根据 per_gpu_layers 分配到不同的 GPU 上
    for i in range(num_layers):
        # 如果当前 GPU 已经分配的层数达到预期，则切换到下一个 GPU
        if used >= per_gpu_layers:
            gpu_target += 1
            # 对于最后一个 GPU，确保 used 至少为1，否则重新计数为0（但若非最后一个，则重置为0）
            used = 0 if gpu_target < num_gpus - 1 else 1
        # 确保 GPU 编号不超过 GPU 总数量
        assert gpu_target < num_gpus
        # 分配当前层到对应的 GPU
        device_map[f'model.layers.{i}'] = gpu_target
        used += 1
    return device_map

# 根据指定的 GPU 数量和模型层数创建设备映射，这里假设有 4 个 GPU 和 60 层 transformer 层
# device_map = get_device_map(num_gpus=4, num_layers=27)

# 加载预训练的分词器，模型文件位于指定的目录（支持远程代码信任）
tokenizer = AutoTokenizer.from_pretrained(
    "/data/deepseek-models/DeepSeek-V2-Coder-236B", 
    trust_remote_code=True
)

model_dir = "/data/deepseek-models/DeepSeek-V2-Coder-236B-Parallel-GPTQ-Int3-Int4/"
#model_dir = "/data/hefly/deepseek/models/deepseek_v2_lite_4_4_4_30/"
# 加载预训练的因果语言模型，并指定设备映射、远程代码信任和数据类型
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    device_map='auto',
    trust_remote_code=True,
    torch_dtype=torch.bfloat16
)

# 定义输入文本，要求模型写出快速排序算法的代码
input_text = "#How many states are there in the USA, pelease list some of them"

# 使用分词器将输入文本转化为模型所需的张量，并转移到模型所在的设备上
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

# 生成模型输出，设置最大生成长度为 256 个 token
outputs = model.generate(**inputs, max_length=256)

# 将生成的 token 转换回文本，并跳过特殊 token（比如 <EOS> 等），打印生成的文本
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
