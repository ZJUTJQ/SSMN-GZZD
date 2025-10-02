import torch
import torch.nn as nn
from pytorch_wavelets import DWT1DForward, DWT1DInverse  # 使用一维小波变换

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Down_wt_1D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(Down_wt_1D, self).__init__()
        # 一维小波变换 (J=1表示分解1层)
        self.wt = DWT1DForward(J=1, mode='zero', wave='db6').to(device)
        
        self.conv_bn_relu = nn.Sequential(
            nn.Conv1d(in_ch * 2, out_ch, kernel_size=1, stride=1).to(device),
            nn.BatchNorm1d(out_ch).to(device),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        yL, yH = self.wt(x)  # 一维小波分解
        yH = yH[0]
        x = torch.cat([yL, yH], dim=1)
        return self.conv_bn_relu(x)

class Up_wt_1D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(Up_wt_1D, self).__init__()
        self.iwt = DWT1DInverse(mode='zero', wave='haar').to(device)
        
        self.conv_bn_relu = nn.Sequential(
            nn.Conv1d(in_ch, out_ch * 2, kernel_size=1, stride=1).to(device),
            nn.BatchNorm1d(out_ch * 2).to(device),
            nn.ReLU(inplace=True),
        )
        self.out_ch = out_ch

    def forward(self, x):
        # 输入形状: (batch, in_ch, length)
        x = self.conv_bn_relu(x)
        
        # 将输入拆分为低频和高频分量
        # 低频分量: (batch, out_ch, length)
        yL = x[:, :self.out_ch, :]
        
        # 高频分量: (batch, out_ch, length)
        # 注意：一维小波反变换需要将高频分量放入列表中
        yH = [x[:, self.out_ch:, :]]
        
        # 执行小波反变换（上采样）
        x_recon = self.iwt((yL, yH))
        return x_recon

# 测试代码
if __name__ == '__main__':
    block_1 = Down_wt_1D(1, 64).to(device)
    # 假设输入为 (batch, channel, length)
    input_tensor = torch.randn(90, 1, 256).to(device)
    output = block_1(input_tensor)
    print("Input shape:", input_tensor.shape)
    print("Output shape:", output.shape)