import math
import time

import torch
import transformers
import torch.nn as nn
from .quantizer import Quantizer

DEBUG = True
torch.set_printoptions(threshold=float('inf'))
torch.backends.cuda.matmul.allow_tf32 = False # 启用后可以加速
torch.backends.cudnn.allow_tf32 = False

class SMMSGPT:
    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0

    def add_batch(self, inp, out):
        if DEBUG:
            self.inp1 = inp
            self.out1 = out
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())

    def fasterprune(
        self, sparsity, prunen=0, prunem=0, blocksize=128, percdamp=.01):
        W = self.layer.weight.data.clone()
        print(W.shape)
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            print('do this trans')
            W = W.t()
        W = W.float()

        if hasattr(self, 'quantizer'):
            if not self.quantizer.ready():
                self.quantizer.find_params(W, weight=True)
        tick = time.time()
        H = self.H
        del self.H

        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)

        # smmsgpt
        W_p = W.clone()
        H_p = torch.linalg.cholesky(H, upper=True) # 用于sparsegpt中求取的海森矩阵的上三角矩阵
        mask = torch.zeros_like(W) == 1
        mask = torch.zeros_like(W) == 1
        # # 使用sparsegpt的方式寻找最优mask
        for i1 in range(0, self.columns, 128):
            i2 = min(i1 + 128, self.columns)
            count = i2 - i1
            W1 = W_p[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            H_p1 = H_p[i1:i2, i1:i2]

            if prunen == 0:
                tmp = W1 ** 2 / (torch.diag(H_p1).reshape((1, -1))) ** 2
                thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
                mask1 = tmp <= thresh
            else:
                mask1 = torch.zeros_like(W1) == 1
            for i in range(count):
                w = W1[:, i]
                d = H_p1[i, i]
                if prunen != 0 and i % prunem == 0:
                    tmp = W1[:, i:(i + prunem)] ** 2 / (torch.diag(H_p1)[i:(i + prunem)].reshape((1, -1))) ** 2
                    mask1.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)
                q = w.clone()
                q[mask1[:, i]] = 0

                if hasattr(self, 'quantizer'):
                    q = quantize(
                        q.unsqueeze(1), self.quantizer.scale, self.quantizer.zero, self.quantizer.maxq
                    ).flatten()
                Q1[:, i] = q

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(H_p1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
            mask[:, i1:i2] = mask1
            W_p[:, i1:i2] = Q1
            W_p[:, i2:] -= Err1.matmul(H_p[i1:i2, i2:])
        
        # 使用2：4直取的方式选取mask
        W_p = W.clone()
        H_p = torch.linalg.cholesky(H, upper=True)
        mask = torch.zeros_like(W) == 1
        for i1 in range(0, self.columns, 128):
           i2 = min(i1 + 128, self.columns)
           count = i2 - i1
           W1 = W_p[:, i1:i2].clone()
           H_p1 = H_p[i1:i2, i1:i2]

           if prunen == 0: # 非结构化选取mask
               tmp = W1 ** 2 / (torch.diag(H_p1).reshape((1, -1))) ** 2
               thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
               mask1 = tmp <= thresh
           else:
               mask1 = torch.zeros_like(W1) == 1

           for i in range(count):
               w = W1[:, i]
               d = H_p1[i, i]
               if prunen != 0 and i % prunem == 0:
                   tmp = W1[:, i:(i + prunem)] ** 2 / (torch.diag(H_p1)[i:(i + prunem)].reshape((1, -1))) ** 2
                   mask1.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)
           mask[:, i1:i2] = mask1

        Hinv = H # 直接用求逆后的结果
        ErrorNew = 0
        for i in range(self.rows):
            mask_i = mask[i, :]
            w_i = W[i, :][mask_i]
            H_ilocal = Hinv[mask_i][:, mask_i]
            H_ilocal = torch.linalg.cholesky(H_ilocal)
            H_ilocal = torch.cholesky_inverse(H_ilocal)
            lambda_i = H_ilocal.matmul(w_i.t())
            chg_w = Hinv[:, mask_i].matmul(lambda_i.t())
            W[i, :] -= chg_w
            W[i, :][mask_i] = 0
            ErrorNew += 1 / 2 * (lambda_i.matmul(w_i.t()))
        print('ErrorNew', ErrorNew)

        torch.cuda.synchronize()
        print('time %.2f' % (time.time() - tick))
        if isinstance(self.layer, transformers.Conv1D): # 
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
        if DEBUG:
            print(torch.sum((self.layer(self.inp1) - self.out1) ** 2)) # 使用输入和输出进行对比

    # 释放
    def free(self):
        if DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H = None
        torch.cuda.empty_cache()


__all__ = ["SMMSGPT"]
