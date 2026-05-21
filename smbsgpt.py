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

def balance_mask(mask: torch.Tensor):
    """
    mask: [rows, cols] bool tensor

    返回:
        new_mask: 每行 True 数量都相同的新 mask
    """

    assert mask.dtype == torch.bool

    # 拷贝，避免修改原始 mask
    new_mask = mask.clone()

    # 每行 True 数量
    row_counts = new_mask.sum(dim=1)

    # 目标数量（最大值）
    max_count = row_counts.max().item()

    rows, cols = new_mask.shape

    for i in range(rows):

        current_count = row_counts[i].item()

        # 已经满足
        if current_count >= max_count:
            continue

        # 需要补多少个 True
        need = max_count - current_count

        # 找到当前 False 的位置
        false_indices = (~new_mask[i]).nonzero(as_tuple=True)[0]

        # 随机选 need 个位置
        rand_perm = torch.randperm(len(false_indices))[:need]

        selected = false_indices[rand_perm]

        # 设为 True
        new_mask[i, selected] = True

    return new_mask

def find_smooth_params(x):
    X = x.clone()
    dev = x.device
    tmp = torch.zeros(X.shape[0], device=dev)
    xmin = torch.minimum(X.min(1)[0], tmp)
    xmax = torch.maximum(X.max(1)[0], tmp)
    maxq = 3
    best_k = -1
    best = torch.full([X.shape[0]], float('inf'), device=dev)
    k = 1
    best_mask = torch.zeros_like(X, dtype=torch.bool)
    best_lower = float('inf')
    best_upper = float('-inf')
    best_error = float('inf')
    best_factor = 1

    old_x = X.clone()
    tukey_cache = {}

    for factor in [0.9]:
        # for k in (1.5, 2, 3, 4, 5, 6):
        for k in (8, 9, 10): 
            x = X.clone()

            mask_global, lower, upper = tukey_outlier_mask(
                x, k=k, dim=None
            )

            x[mask_global] *= factor
            old_x = X.clone()

            xmin1 = torch.minimum(x.min(1)[0], tmp)
            xmax1 = torch.maximum(x.max(1)[0], tmp)

            scale1 = (xmax1 - xmin1) / maxq
            zero1 = torch.round(-xmin1 / scale1)

            q = quantize(
                x,
                scale1.unsqueeze(1),
                zero1.unsqueeze(1),
                maxq
            )

            q -= old_x
            q.abs_()
            q.pow_(2.4)

            err = torch.sum(q, 1)
            tmp = err < best

            if torch.any(tmp):
                best[tmp] = err[tmp]
                best_k = k
                best_upper = upper
                best_lower = lower
                best_factor = factor
                best_mask = mask_global
    best_smooth_mask = best_mask
    # print(best_k, best_factor)
    # print('best smooth sum', best_smooth_mask.sum())
    balanced_smooth_mask = balance_mask(best_smooth_mask)
    # print('balanced ', balanced_smooth_mask.shape)
    # print('best smooth', best_smooth_mask.shape)

    return balanced_smooth_mask, best_smooth_mask, best_factor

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

        W_p = W.clone()
        H_p = torch.linalg.cholesky(H, upper=True)
        mask = torch.zeros_like(W) == 1
        # 使用sparsegpt的方式寻找最优mask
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

        Hinv = H
        for i1 in range(0, self.columns, blocksize): # blocksize为分块并行计算的大小
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1
            W1 = W[:, i1:i2].clone()
            Hinv1 = Hinv[i1:i2, i1:i2].clone()
            mask1 = mask[:, i1:i2]

            for b1 in range(0, self.rows, 1024):
                b2 = min(b1 + 1024, self.rows)
                w_b = W1[b1:b2, :].clone()
                mask_b = mask1[b1:b2, :]
                w_ib = w_b[mask_b].reshape(w_b.shape[0], -1)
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
                for ik in range(count):
                    w_b[:, ik][mask_b[:, ik]] = 0
                W1[b1:b2, :] = w_b
            W[:, i1:i2] = W1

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