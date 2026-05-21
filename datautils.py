import random

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, LlamaTokenizer


def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)

def get_tokenizer(model):
    if "llama" in model.lower():
        # tokenizer = LlamaTokenizer.from_pretrained(model, use_fast=True)
        tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
        tokenizer.pad_token_id = tokenizer.eos_token_id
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

# 非镜像上的数据集地址：'/data/hefly/sparsegpt/datasets/wikitext'
# 镜像上的数据集地址：'dataset_for_llama'
def get_wikitext2(nsamples, seed, seqlen, model, tokenizer):
    traindata = load_dataset('dataset_for_sparse/wikitext', data_files={'train': 'wikitext-train.arrow'} , split='train')
    testdata = load_dataset('dataset_for_sparse/wikitext', data_files={'test': 'wikitext-test.arrow'}, split='test')

    trainenc = tokenizer(" ".join(traindata['text']), return_tensors='pt') # key='text'
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        attention_mask = inp.ne(tokenizer.pad_token_id)
        trainloader.append(dict(input_ids=inp, attention_mask=attention_mask))
    return trainloader, testenc

def get_ptb(nsamples, seed, seqlen, model, tokenizer):
    traindata = load_dataset('/data/hefly/sparsegpt/datasets/ptb', data_files={'train': 'ptb_text_only-train.arrow'}, split='train') # 加载训练数据集
    testdata = load_dataset('/data/hefly/sparsegpt/datasets/ptb', data_files={'test':'ptb_text_only-test.arrow'}, split='test') # 加载验证数据集

    trainenc = tokenizer(" ".join(traindata['sentence']), return_tensors='pt') # 空格之后连接句子序列
    testenc = tokenizer(" ".join(testdata['sentence']), return_tensors='pt') # key='sentence'

    random.seed(seed) # 设置随机种子移确保结果可以复现
    trainloader = [] # 初始化训练数据集加载列表
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1) # 随机选取连接后文段中连续2048个字符为一组的文段
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_c4(nsamples, seed, seqlen, model, tokenizer):
    traindata = load_dataset('dataset_for_sparse/allenai_c4', data_files={'train': 'c4-train.00000-of-01024.json.gz'}, split='train')
    valdata = load_dataset('dataset_for_sparse/allenai_c4', data_files={'validation': 'c4-validation.00000-of-00008.json.gz'}, split='validation')
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples): # 获取要本数量
        while True: # c4数据集中有大量超出2048长度的文段
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt') 
            if trainenc.input_ids.shape[1] > seqlen:
                break
        # 上面选出超出2048长度以进一步处理
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1) # 随机选取但是要保证后面的长度要满足2048
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j] # 获取从i到j的输入序列
        attention_mask = inp.ne(tokenizer.pad_token_id)
        trainloader.append(dict(input_ids=inp, attention_mask=attention_mask))

    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt') # 测试集拼接并截断选取
    valenc = valenc.input_ids[:, :(256 * seqlen)] 
    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids
    valenc = TokenizerWrapper(valenc) # 包装验证数据，使其具有与其他数据一致的接口
    return trainloader, valenc

def get_clue(nsamples, seed, seqlen, model, tokenizer):
    # data_files是一个字典split需要 # load_dataset可以读取json文件
    traindata = load_dataset('/data/hefly/sparsegpt/datasets/clue', data_files={"train": "clue_train.json"}, split='train')
    valdata = load_dataset('/data/hefly/sparsegpt/datasets/clue', data_files={"test": "clue_test.json"},split='test')
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples): 
        while True:
            i = random.randint(0, len(traindata) - 1) 
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
    valenc = valenc.input_ids[:, :(256 * seqlen)]
    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids
    valenc = TokenizerWrapper(valenc)
    return trainloader, valenc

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

