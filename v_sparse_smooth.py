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
        
        # sparsegpt完成稀疏
        Losses = torch.zeros(self.rows, device=self.dev)
        mask_sparsed_all = torch.zeros_like(W) == 1
        for i1_sparse in range(0, self.columns, blocksize):
            i2_sparse = min(i1_sparse + blocksize, self.columns)
            count = i2_sparse - i1_sparse
            W_sparse = W[:, i1_sparse:i2_sparse].clone()
            Q_sparse = torch.zeros_like(W_sparse)
            Err_sparse = torch.zeros_like(W_sparse)
            Losses_sparse = torch.zeros_like(W_sparse)
            H_p_sparse = H_p[i1_sparse:i2_sparse, i1_sparse:i2_sparse]

            if True:#prunen == 0:
                tmp = W_sparse ** 2 / (torch.diag(H_p_sparse).reshape((1, -1))) ** 2
                thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * 0.5)] # ->暂时强制为0.5
                mask_sparsed = tmp <= thresh
            else:
                mask_sparsed = torch.zeros_like(W_sparse) == 1
            mask_sparsed_all[:,i1_sparse:i2_sparse]=mask_sparsed
            for i in range(count):
                w = W_sparse[:, i]
                d = H_p_sparse[i, i]
                # if prunen != 0 and i % prunem == 0:
                #     tmp = W_sparse[:, i:(i + prunem)] ** 2 / (torch.diag(H_p_sparse)[i:(i + prunem)].reshape((1, -1))) ** 2
                #     mask_sparsed.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)
                # if 4 != 0 and i % 8 == 0:
                #     tmp = W_sparse[:, i:(i + 8)] ** 2 / (torch.diag(H_p_sparse)[i:(i + 8)].reshape((1, -1))) ** 2
                #     mask_sparsed.scatter_(1, i + torch.topk(tmp, 4, dim=1, largest=False)[1], True)
                    
                q = w.clone()
                q[mask_sparsed[:, i]] = 0

                if hasattr(self, 'quantizer'):
                    q = quantize(
                        q.unsqueeze(1), self.quantizer.scale, self.quantizer.zero, self.quantizer.maxq
                    ).flatten()
                Q_sparse[:, i] = q
                Losses_sparse[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W_sparse[:, i:] -= err1.unsqueeze(1).matmul(H_p_sparse[i, i:].unsqueeze(0))
                Err_sparse[:, i] = err1

            W[:, i1_sparse:i2_sparse] = Q_sparse
            Losses += torch.sum(Losses_sparse, 1) / 2
            W[:, i2_sparse:] -= Err_sparse.matmul(H_p[i1_sparse:i2_sparse, i2_sparse:]) # 与误差行列对齐
        

        '''
        # 下面代码的意思128的大小使用sparsegpt进行误差传递，然后使用smms的方法，将多个128合并到一起进行误差修复
        blockratio=4 # 块内误差补齐块大小与块间误差传递块大小比值
        block_count=0
        W1 = None
        mask1=None
        mask2=None
        Hinv1=None
        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            W_sparsegpt=W[:, i1:i2].clone()
            H_p1 = H_p[i1:i2, i1:i2]
            Err1 = torch.zeros_like(W_sparsegpt)
            mask_sparse = torch.zeros_like(W_sparsegpt) == 1
            mask_padding=None

            if block_count%blockratio==0:
                i3 = min(i2 + (blockratio-1)*blocksize, self.columns)
                W1 = W[:, i1:i3].clone()
                mask1=torch.zeros_like(W1) == 1
                mask2=torch.zeros_like(W1) == 1
                Hinv1 = Hinv[i1:i3, i1:i3].clone()
            
            if prunen == 0:
                tmp = W_sparsegpt ** 2 
                thresh = torch.sort(tmp.flatten(),descending=True)[0][int(tmp.numel() * sparsity)] # 这里先把sparsity写死
                #mask_sparse = tmp <= thresh
                mask_sparse = tmp >= thresh
                row_mask_count = mask_sparse.sum(dim=1) # 这里完成填充需要消耗大量的时间
                print(row_mask_count)
                target_mask_num = row_mask_count.max().item()
                mask_padding = torch.zeros_like(mask_sparse, dtype=torch.bool)
                rows, _ = mask_sparse.shape
                for i in range(rows):
                    current_num = row_mask_count[i].item()
                    need = target_mask_num - current_num
                    if need > 0:
                        candidate_idx = (~mask_sparse[i]).nonzero(as_tuple=False).flatten()
                        rand_perm = torch.randperm(candidate_idx.numel())[:need]
                        selected = candidate_idx[rand_perm]
                        mask_padding[i, selected] = True
            else:
                mask_sparse = torch.zeros_like(W_sparsegpt) == 1

            for i in range(i2 - i1):
                w = W_sparsegpt[:, i]
                d = H_p1[i, i]
                if prunen != 0 and i % prunem == 0:
                    tmp = W_sparsegpt[:, i:(i + prunem)] ** 2
                    mask_sparse.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=True)[1], True) # ***值选取方式的不同
                q = w.clone()
                q[mask_sparse[:, i]] = 0.9*q[mask_sparse[:, i]] # ***误差修改的地方
                err1 = (w - q) / d
                W_sparsegpt[:, i:] -= err1.unsqueeze(1).matmul(H_p1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
            W[:, i2:] -= Err1.matmul(H_p[i1:i2, i2:])
            mask1[:,(block_count%blockratio)*blocksize:(block_count%blockratio+1)*blocksize]=mask_sparse
            if mask_padding is not None:
                mask2[:,(block_count%blockratio)*blocksize:(block_count%blockratio+1)*blocksize]=mask_padding

            if block_count%blockratio==(blockratio-1):
                for b1 in range(0, self.rows, 1024): # 这里的512 表示的是多少行为一个batch 不是中间块窗口
                    b2 = min(b1 + 1024, self.rows)
                    w_b = W1[b1:b2, :].clone()
                    mask_b_sparse=None
                    mask_b_padding=None
                    mask_b=None
                    if mask2 is not None:
                        mask_b_sparse=mask1[b1:b2, :]
                        mask_b_padding=mask2[b1:b2, :] # write mask1 is mask*2 not equit mask1+mask2
                        mask_b = mask_b_sparse | mask_b_padding
                        w_b_tmp = w_b.clone()
                        w_b_tmp[mask_b_sparse] = w_b_tmp[mask_b_sparse] * 0.1
                        w_b_tmp[mask_b_padding] = 0.0
                        w_ib = w_b_tmp[mask_b].reshape(w_b.shape[0], -1) # 转化为原来行对应的行数
                        w_ib = w_ib.unsqueeze(1)
                    else:
                        mask_b = mask1[b1:b2, :]
                        w_ib = w_b[mask_b].reshape(w_b.shape[0], -1) # 转化为原来行对应的行数
                        w_ib = w_ib.unsqueeze(1)
                        w_ib = w_ib*0.1 # ***变为0->w 变为0.9w->0.1w a+b=1
                    Hinv_source = Hinv1.unsqueeze(0).expand(mask_b.shape[0], -1, -1)
                    M_1 = mask_b.unsqueeze(1).expand(-1, Hinv1.shape[0], -1)
                    Hinv_source = Hinv_source[M_1].reshape(mask_b.shape[0], -1, w_ib.shape[2])
                    M_2 = mask_b.unsqueeze(-1).expand(-1, -1, w_ib.shape[2])
                    Hinv_local = Hinv_source[M_2].reshape(mask_b.shape[0], -1, w_ib.shape[2])
                    Hinv_local = torch.linalg.cholesky(Hinv_local)
                    Hinv_local = torch.cholesky_inverse(Hinv_local)
                    lambda_ib = torch.bmm(Hinv_local, w_ib.transpose(1, 2)) # **对应到成比例的δw
                    chg_w = torch.bmm(Hinv_source, lambda_ib).squeeze(-1)
                    w_b -= chg_w
                    for ik in range(i2 - i1 + (blockratio-1) * blocksize): # 这里有可能最后一个块无法满足足额的块大小
                        if mask_b_sparse is not None:
                            w_b[:, ik][mask_b_sparse[:, ik]] = 0.9*w_b[:, ik][mask_b_sparse[:, ik]]
                        else:
                            w_b[:, ik][mask_b[:, ik]] = 0.9*w_b[:, ik][mask_b[:, ik]]
                    W1[b1:b2, :] = w_b
                W[:, i1 - (blockratio-1) * blocksize:i2] = W1
            block_count=block_count + 1
        '''

        mask = torch.zeros_like(W) == 1
        # 在权重矩阵上直接2：4选取
        for i1 in range(0, self.columns, 128):
            i2 = min(i1 + 128, self.columns)
            count = i2 - i1
            W1 = W[:, i1:i2].clone()
            H_p1 = H_p[i1:i2, i1:i2]

            if prunen == 0: # 非结构化选取mask
                tmp = W1 ** 2 / (torch.diag(H_p1).reshape((1, -1))) ** 2
                thresh = torch.sort(tmp.flatten(),descending=True)[0][int(tmp.numel() * sparsity)]
                mask1 = tmp >= thresh
            else:
                mask1 = torch.zeros_like(W1) == 1
                for i in range(count):
                    if prunen != 0 and i % prunem == 0:
                        tmp = W1[:, i:(i + prunem)] ** 2 / (torch.diag(H_p1)[i:(i + prunem)].reshape((1, -1))) ** 2
                        mask1.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)

            mask[:, i1:i2] = mask1

        Hinv = H # 直接用求逆后的结果
        ErrorNew = 0
        for i in range(self.rows):
            mask_i = mask[i, :]
            w_i = 0.1*W[i, :][mask_i]
            H_ilocal = Hinv[mask_i][:, mask_i]
            H_ilocal = torch.linalg.cholesky(H_ilocal)
            H_ilocal = torch.cholesky_inverse(H_ilocal)
            lambda_i = H_ilocal.matmul(w_i.t())
            chg_w = Hinv[:, mask_i].matmul(lambda_i.t())
            W[i, :] -= chg_w
            W[i, :][mask_i] = 0.9 * W[i, :][mask_i]
            ErrorNew += 1 / 2 * (lambda_i.matmul(w_i.t()))
        print('ErrorNew', ErrorNew)


        W[mask_sparsed_all]=0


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
