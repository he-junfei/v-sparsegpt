import torch
import torch.nn as nn


DEV = torch.device('cuda') # 指定设备


def find_layers(module, layers=[nn.Conv2d, nn.Linear], name=''):
    '''递归地查找指定类型的层'''
    if type(module) in layers: # 在此处按照名字/类型来查找子层
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res
