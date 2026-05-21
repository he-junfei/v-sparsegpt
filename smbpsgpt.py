import math
import time

import torch
import transformers

from quant import *
import itertools

DEBUG = True
torch.set_printoptions(threshold=float('inf'))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class SparseGPT:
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
        self,sparsity, prunen=0, prunem=0, blocksize=128, percdamp=.01):
        W = self.layer.weight.data.clone()
        print(W.shape)
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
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

        Hinv = H
        H_p = torch.linalg.cholesky(H, upper=True)
        # 下面代码的意思128的大小使用sparsegpt进行误差传递，然后使用smms的方法，将多个128合并到一起进行误差修复
        blockratio=24 # 块内误差补齐块大小与块间误差传递块大小比值
        block_count=0
        W1 = None
        mask1=None
        Hinv1=None
        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            W_sparsegpt=W[:, i1:i2].clone()
            H_p1 = H_p[i1:i2, i1:i2]
            Err1 = torch.zeros_like(W_sparsegpt)
            mask_sparse = torch.zeros_like(W_sparsegpt) == 1

            if block_count%blockratio==0:
                i3 = min(i2 + (blockratio-1)*blocksize, self.columns)
                W1 = W[:, i1:i3].clone()
                mask1=torch.zeros_like(W1) == 1
                Hinv1 = Hinv[i1:i3, i1:i3].clone()

            for i in range(i2 - i1):
                w = W_sparsegpt[:, i]
                d = H_p1[i, i]
                if prunen != 0 and i % prunem == 0:
                    tmp = W_sparsegpt[:, i:(i + prunem)] ** 2 / (torch.diag(H_p1)[i:(i + prunem)].reshape((1, -1))) ** 2
                    mask_sparse.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)
                q = w.clone()
                q[mask_sparse[:, i]] = 0
                err1 = (w - q) / d
                W_sparsegpt[:, i:] -= err1.unsqueeze(1).matmul(H_p1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
            W[:, i2:] -= Err1.matmul(H_p[i1:i2, i2:])
            mask1[:,(block_count%blockratio)*blocksize:(block_count%blockratio+1)*blocksize]=mask_sparse

            if block_count%blockratio==(blockratio-1):
                for b1 in range(0, self.rows, 128): # 这里的512 表示的是多少行为一个batch 不是中间块窗口
                    b2 = min(b1 + 128, self.rows)
                    w_b = W1[b1:b2, :].clone()
                    mask_b = mask1[b1:b2, :]
                    w_ib = w_b[mask_b].reshape(w_b.shape[0], -1) # 转化为原来行对应的行数
                    w_ib = w_ib.unsqueeze(1)
                    Hinv_source = Hinv1.unsqueeze(0).expand(mask_b.shape[0], -1, -1)
                    M_1 = mask_b.unsqueeze(1).expand(-1, Hinv1.shape[0], -1)
                    Hinv_source = Hinv_source[M_1].reshape(mask_b.shape[0], -1, w_ib.shape[2])
                    M_2 = mask_b.unsqueeze(-1).expand(-1, -1, w_ib.shape[2])
                    Hinv_local = Hinv_source[M_2].reshape(mask_b.shape[0], -1, w_ib.shape[2])
                    Hinv_local = torch.linalg.cholesky(Hinv_local)
                    Hinv_local = torch.cholesky_inverse(Hinv_local)
                    lambda_ib = torch.bmm(Hinv_local, w_ib.transpose(1, 2))
                    chg_w = torch.bmm(Hinv_source, lambda_ib).squeeze(-1)
                    w_b -= chg_w
                    for ik in range(i2 - i1 + (blockratio-1) * blocksize): # 这里有可能最后一个块无法满足足额的块大小
                        w_b[:, ik][mask_b[:, ik]] = 0
                    W1[b1:b2, :] = w_b
                W[:, i1 - (blockratio-1) * blocksize:i2] = W1
            block_count=block_count + 1

        torch.cuda.synchronize()
        print('time %.2f' % (time.time() - tick))
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
        if DEBUG:
            print(torch.sum((self.layer(self.inp1) - self.out1) ** 2))

    def free(self):
        if DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H = None
        torch.cuda.empty_cache()
