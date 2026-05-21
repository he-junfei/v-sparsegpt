import random

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, LlamaTokenizer


def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)

def get_tokenizer(model):
    '''这段代码的主要作用是根据模型名称选择合适的tokenizer，并对包含llama的模型进行特殊处理--->确保起始和结束标记的值兼容某个特定版本的transformers 库'''
    if "llama" in model.lower():
        tokenizer = LlamaTokenizer.from_pretrained(model, use_fast=False)
        # fix for transformer 4.28.0.dev0 compatibility
        if tokenizer.bos_token_id != 1 or tokenizer.eos_token_id != 2:
            try:
                tokenizer.bos_token_id = 1
                tokenizer.eos_token_id = 2
            except AttributeError:
                pass
    else:
        tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
    return tokenizer

def get_wikitext2(nsamples, seed, seqlen, model, tokenizer):

    traindata = load_dataset('/data/hefly/sparsegpt/datasets/wikitext', data_files={'train': 'wikitext-train.arrow'}, split='train')
    testdata = load_dataset('/data/hefly/sparsegpt/datasets/wikitext', data_files={'test': 'wikitext-test.arrow'}, split='test')

    trainenc = tokenizer(" ".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_ptb(nsamples, seed, seqlen, model, tokenizer):
    traindata = load_dataset('/data/hefly/sparsegpt/datasets/ptb', data_files={'train': 'ptb_text_only-train.arrow'}, split='train') # 加载训练数据集
    testdata = load_dataset('/data/hefly/sparsegpt/datasets/ptb', data_files={'test': 'ptb_text_only-test.arrow'}, split='test') # 加载验证数据集

    trainenc = tokenizer(" ".join(traindata['sentence']), return_tensors='pt') # 空格之后连接句子序列
    testenc = tokenizer(" ".join(testdata['sentence']), return_tensors='pt') # 空格之后连接句子序列

    random.seed(seed) # 设置随机种子移确保结果可以复现
    trainloader = [] # 初始化训练数据集加载列表
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_c4(nsamples, seed, seqlen, model, tokenizer):
    '''测试模型生成能力的强弱，所以前面需要有固定输入的长度，选择的2048，如果长度小于2048，则无法达到效果'''
    # data_files是一个字典split需要
    traindata = load_dataset(
        '/data/hefly/sparsegpt/datasets/allenai_c4', data_files={'train': 'c4-train.00000-of-01024.json.gz'}, split='train'
    ) # 加载训练数据集
    valdata = load_dataset(
        '/data/hefly/sparsegpt/datasets/allenai_c4', data_files={'validation': 'c4-validation.00000-of-00008.json.gz'}, split='validation'
    ) # 加载验证数据集
    random.seed(seed) # 设置随机种子移确保结果可以复现
    trainloader = [] # 初始化训练数据集加载列表
    for _ in range(nsamples): # 生成nsamples个样本
        while True: # 无线循环，直到满足条件为止
            i = random.randint(0, len(traindata) - 1) # 在样本中随机选择一个实例
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt') # 将输入的文本数字化
            if trainenc.input_ids.shape[1] > seqlen: # 如果序列长度大于设定值
                break # 退出循环
        # 在超出seqlen的长度中选择需要测试的token序列
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1) # 在符合条件的序列中的初始位置选择一个位置
        j = i + seqlen # 计算序列的结束位置
        inp = trainenc.input_ids[:, i:j] # 获取从i到j的输入序列
        tar = inp.clone() # 克隆输入序列作为目标序列
        tar[:, :-1] = -100 # 将目标序列的前面部分设置为-100（表示这里不计算损失）
        trainloader.append((inp, tar)) # 将输入序列和目标序列元组添加到训练数据加载列表

    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt') # 将验证数据集中的前1100个文本连接并编码
    valenc = valenc.input_ids[:, :(256 * seqlen)] # 截取编码结果中的前256 * seqlen个标记

    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids
    valenc = TokenizerWrapper(valenc) # 包装验证数据，使其具有与其他数据一致的接口

    return trainloader, valenc # 返回训练数据加载列表和验证数据

def get_clue(nsamples, seed, seqlen, model, tokenizer):
    '''测试模型生成能力的强弱，所以前面需要有固定输入的长度，选择的2048，如果长度小于2048，则无法达到效果'''
    # data_files是一个字典split需要
    traindata = load_dataset(
        '/data/hefly/sparsegpt/datasets/clue', data_files={"train": "clue_train.json"}, split='train')

    valdata = load_dataset(
        '/data/hefly/sparsegpt/datasets/clue', data_files={"test": "clue_test.json"},
        split='test')
    random.seed(seed)  # 设置随机种子移确保结果可以复现
    trainloader = []  # 初始化训练数据集加载列表
    for _ in range(nsamples):  # 生成nsamples个样本
        while True:  # 无线循环，直到满足条件为止
            i = random.randint(0, len(traindata) - 1)  # 在样本中随机选择一个实例
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')  # 将输入的文本数字化
            if trainenc.input_ids.shape[1] > seqlen:  # 如果序列长度大于设定值
                break  # 退出循环
        # 在超出seqlen的长度中选择需要测试的token序列
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)  # 在符合条件的序列中的初始位置选择一个位置
        j = i + seqlen  # 计算序列的结束位置
        inp = trainenc.input_ids[:, i:j]  # 获取从i到j的输入序列
        tar = inp.clone()  # 克隆输入序列作为目标序列
        tar[:, :-1] = -100  # 将目标序列的前面部分设置为-100（表示这里不计算损失）
        trainloader.append((inp, tar))  # 将输入序列和目标序列元组添加到训练数据加载列表

    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')  # 将验证数据集中的前1100个文本连接并编码
    valenc = valenc.input_ids[:, :(256 * seqlen)]  # 截取编码结果中的前256 * seqlen个标记

    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids

    valenc = TokenizerWrapper(valenc)  # 包装验证数据，使其具有与其他数据一致的接口

    return trainloader, valenc  # 返回训练数据加载列表和验证数据


def get_loaders(name, nsamples=128, seed=0, seqlen=2048, model=''):
    tokenizer = get_tokenizer(model) # 获取分词器
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, model, tokenizer)
    if 'ptb' in name:
        return get_ptb(nsamples, seed, seqlen, model, tokenizer)
    if 'c4' in name:
        return get_c4(nsamples, seed, seqlen, model, tokenizer)
    if 'clue' in name:
        return get_clue(nsamples, seed, seqlen, model, tokenizer)
