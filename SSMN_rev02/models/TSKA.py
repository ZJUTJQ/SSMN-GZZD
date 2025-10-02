import torch
import torch.nn as nn
from einops import rearrange


class Attention1D(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention1D, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        # 使用1D卷积处理序列数据
        self.qkv = nn.Conv1d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv1d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv1d(dim, dim, kernel_size=1, bias=bias)
        self.attn_drop = nn.Dropout(0.)

        # 可学习的注意力组合权重
        self.attn1 = nn.Parameter(torch.tensor([0.2]), requires_grad=True)
        self.attn2 = nn.Parameter(torch.tensor([0.2]), requires_grad=True)
        self.attn3 = nn.Parameter(torch.tensor([0.2]), requires_grad=True)
        self.attn4 = nn.Parameter(torch.tensor([0.2]), requires_grad=True)

    def forward(self, x):
        # 输入形状: (seq_len, batch_size, dim) -> (90, 1, 256)
        # 转换为卷积需要的格式: (batch_size, dim, seq_len)
        x = x.permute(1, 2, 0)  # 现在形状是 (1, 256, 90)

        b, c, l = x.shape

        # 1D卷积处理
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # 重组为多头格式: (batch, heads, features, seq_len)
        q = rearrange(q, 'b (head c) l -> b head c l', head=self.num_heads)
        k = rearrange(k, 'b (head c) l -> b head c l', head=self.num_heads)
        v = rearrange(v, 'b (head c) l -> b head c l', head=self.num_heads)

        # 序列维度归一化
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        # 计算注意力分数
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        seq_len = attn.size(-1)

        # 初始化四种稀疏注意力掩码
        masks = []
        keep_ratios = [0.5, 2 / 3, 0.75, 0.8]

        for ratio in keep_ratios:
            k_val = max(1, int(seq_len * ratio))  # 确保至少保留1个元素
            # 创建掩码并保留topk元素
            mask = torch.zeros_like(attn, requires_grad=False)
            indices = torch.topk(attn, k=k_val, dim=-1, largest=True)[1]
            mask.scatter_(-1, indices, 1.0)
            masks.append(mask)

        # 计算四种稀疏注意力
        attn_outputs = []
        for mask in masks:
            sparse_attn = torch.where(mask > 0, attn, torch.full_like(attn, float('-inf')))
            sparse_attn = sparse_attn.softmax(dim=-1)
            attn_outputs.append(sparse_attn @ v)

        # 加权组合不同稀疏度的注意力结果
        out = (attn_outputs[0] * self.attn1 +
               attn_outputs[1] * self.attn2 +
               attn_outputs[2] * self.attn3 +
               attn_outputs[3] * self.attn4)

        # 重组输出形状: (batch, channels, seq_len)
        out = rearrange(out, 'b head c l -> b (head c) l')
        out = self.project_out(out)

        # 转换回原始格式: (seq_len, batch_size, dim)
        out = out.permute(2, 0, 1)  # 从 (1, 256, 90) 回到 (90, 1, 256)

        return out


if __name__ == '__main__':
    # 测试模块 (90, 1, 256)
    block = Attention1D(dim=256, num_heads=8, bias=False)

    # 输入形状: (seq_len, batch_size, dim)
    input_tensor = torch.rand(90, 1, 256)
    output = block(input_tensor)

    print("输入尺寸:", input_tensor.size())
    print("输出尺寸:", output.size())