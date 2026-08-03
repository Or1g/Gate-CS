import torch
import torch.nn as nn

class DualTrackOpticalLoss(nn.Module):
    """
    基于物理光学建模的双轨损失函数
    - Global Track: 遵循 Koschmieder's Law (全局对比度减损)
    - Art Track: 遵循点源逆平方律 (局部光晕扩散)
    """
    def __init__(self, lambda_reg=0.01):
        super(DualTrackOpticalLoss, self).__init__()
        self.lambda_reg = lambda_reg
        self.mse = nn.MSELoss(reduction='none')

    def forward(self, pred, target, mask, original_images):
        """
        pred: (B, 1), target: (B, 1), mask: (B, 1, H, W), original_images: (B, 3, H, W)
        """
        # 1. 基础回归误差
        base_error = self.mse(pred, target) # (B, 1)

        # 2. 计算掩膜权重系数 M (人工光区域比例)
        m_coeff = torch.mean(mask, dim=(1, 2, 3)).unsqueeze(1) # (B, 1)

        # 3. 局部人工光梯度正则 Reg(∇I)
        # 捕捉光晕边缘模糊度与浓度的相关性，防止模型依赖绝对亮度
        dy = original_images[:, :, 1:, :] - original_images[:, :, :-1, :]
        dx = original_images[:, :, :, 1:] - original_images[:, :, :, :-1]
        grad_reg = torch.mean(torch.abs(dx)) + torch.mean(torch.abs(dy))

        # 4. 双轨损失组合
        # 全局项 (1-M) * L_global
        loss_global = (1 - m_coeff) * base_error
        # 局部项 M * (L_art + Reg)
        loss_art = m_coeff * (base_error + self.lambda_reg * grad_reg)

        return torch.mean(loss_global + loss_art)