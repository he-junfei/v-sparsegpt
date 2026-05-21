import torch
import torch.nn as nn


def quantize(x, scale, zero, maxq):
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)

class Quantizer(nn.Module):

    def __init__(self, shape=1):
        super(Quantizer, self).__init__()
        self.register_buffer('maxq', torch.tensor(0))
        self.register_buffer('scale', torch.zeros(shape))
        self.register_buffer('zero', torch.zeros(shape))

    def configure(
            self,
            bits, perchannel=False, sym=True, 
            mse=False, norm=2.4, grid=100, maxshrink=.8,
            grouprows=1
        ):
        '''配置量化参数'''
        self.maxq = torch.tensor(2 ** bits - 1) # 量化位数
        self.perchannel = perchannel # 是否进行逐通道量化
        self.sym = sym # 是否对称量化
        self.mse = mse # 是否使用均方差优化
        self.norm = norm # 规范化
        self.grid = grid # 量化网格
        self.maxshrink = maxshrink # 最大收缩比例
        self.grouprows = grouprows # 组行数

    def find_params(self, x, weight=False): # weight
        '''查找最佳量化参数'''
        dev = x.device
        self.maxq = self.maxq.to(dev)

        shape = x.shape
        if self.perchannel: # 如果需要逐通道计算
            if weight: # 权重是连接层与层之间的参数，激活是输入与权重作用后的输出
                x = x.flatten(1) # 表示保留整数维度之前的，展平之后的
                if self.grouprows > 1: 
                    x = x.reshape((x.shape[0] // self.grouprows, -1))
            else:
                if len(shape) == 4:
                    x = x.permute([1, 0, 2, 3])
                    x = x.flatten(1)
                if len(shape) == 3:
                    x = x.reshape((-1, shape[-1])).t()
                if len(shape) == 2:
                    x = x.t()
        else: # 如果不是逐通道 则看作整体
            x = x.flatten().unsqueeze(0)

        tmp = torch.zeros(x.shape[0], device=dev)
        xmin = torch.minimum(x.min(1)[0], tmp) # 确保xmin不会大于零
        xmax = torch.maximum(x.max(1)[0], tmp) # 确保xmax不会低于零

        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmin < 0
            if torch.any(tmp):
                xmin[tmp] = -xmax[tmp]  # 此处处理可以保证对称

        # 如果xmin和xmax均为零，将xmin设置为+1，以避免后续计算出现问题
        tmp = (xmin == 0) & (xmax == 0)
        xmin[tmp] = -1
        xmax[tmp] = +1

        # 计算每个通道的量化参数
        self.scale = (xmax - xmin) / self.maxq
        # 如果使用对称量化，将零点zero设置为self.maxq的一半
        if self.sym:
            self.zero = torch.full_like(self.scale, (self.maxq + 1) / 2)
        else:
            self.zero = torch.round(-xmin / self.scale) # 否则就是以最小值为零点

        # 使用均方误差量化参数
        if self.mse:
            # 初始化一个全inf的张量best
            best = torch.full([x.shape[0]], float('inf'), device=dev)
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid 
                xmin1 = p * xmin
                xmax1 = p * xmax
                scale1 = (xmax1 - xmin1) / self.maxq
                zero1 = torch.round(-xmin1 / scale1) if not self.sym else self.zero
                q = quantize(x, scale1.unsqueeze(1), zero1.unsqueeze(1), self.maxq)
                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1) # 误差是对规范后的参数求和
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]

        if not self.perchannel:
            if weight:
                tmp = shape[0]
            else:
                tmp = shape[1] if len(shape) != 3 else shape[2]
            # 扩展scale和zero的大小以匹配原始张量的形状
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)

        if weight:
            if self.grouprows > 1:
                self.scale = self.scale.unsqueeze(1).repeat(1, self.grouprows)
                self.zero = self.zero.unsqueeze(1).repeat(1, self.grouprows)
            shape = [-1] + [1] * (len(shape) - 1) # [-1,1,...]
            # 这段代码的最终目的是创建一个形状列表，其中第一维保持不变，其余维度都设为1，这样做可以使scale和zero在广播时仅在第一个维度上变化
            self.scale = self.scale.reshape(shape)
            self.zero = self.zero.reshape(shape)
            return

        # 根据不同的输入形状，调整scale和zero的形状以匹配原始张量
        if len(shape) == 4:
            self.scale = self.scale.reshape((1, -1, 1, 1))
            self.zero = self.zero.reshape((1, -1, 1, 1))
        if len(shape) == 3:
            self.scale = self.scale.reshape((1, 1, -1))
            self.zero = self.zero.reshape((1, 1, -1)) 
        if len(shape) == 2:
            self.scale = self.scale.unsqueeze(0)
            self.zero = self.zero.unsqueeze(0)

    # 这里对正式量化前进行了除数判断
    def quantize(self, x):
        if self.ready():
            return quantize(x, self.scale, self.zero, self.maxq) # 该函数与这里定义的quantize不同
        return x


    # enabled方法检查量化器是否启用
    def enabled(self):
        return self.maxq > 0

    # ready方法检查量化参数是否已经计算完成
    def ready(self):
        return torch.all(self.scale != 0)


__all__ = ["Quantizer"]
