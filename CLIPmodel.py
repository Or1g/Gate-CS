import sys
sys.path.append(r"D:\lqy\code\AQICNNLSTM-main\resvgg\clip")  # 你的 CLIP 路径
import clip

import torch
from torch import nn


class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(nn.functional.softplus(x))


class CLIPRegressor(nn.Module):
    """
    输入 :
        x : (B,3,224,224)   —— 图像
        t : (B,time_dim)    —— 时间 / 其它结构化特征
    输出 :
        aqi , pm2 , pm10    —— 三个标量预测
    """
    def __init__(self,
                 clip_model_name: str = "ViT-B/32",
                 time_dim: int = 6,
                 dropout: float = 0.30):
        super().__init__()

        # -------------------------------------------------- 1. 载入并冻结 CLIP
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.clip_model, _ = clip.load(clip_model_name, device=device, jit=False)
        for p in self.clip_model.parameters():
            p.requires_grad = False
        print(f"[INFO] CLIP {clip_model_name} loaded on {device}")

        self.feature_dim = self.clip_model.visual.output_dim   # ViT-B/32 -> 512

        # -------------------------------------------------- 2. 图像特征选择 / 聚合
        self.feature_selection   = nn.Linear(self.feature_dim, self.feature_dim)
        self.feature_aggregation = nn.Linear(self.feature_dim, self.feature_dim)

        # -------------------------------------------------- 3. 时间向量编码
        self.time_embed_dim = 32
        self.time_encoder = nn.Sequential(
            nn.Linear(time_dim, 64), nn.ReLU(inplace=True),
            nn.Linear(64,  self.time_embed_dim), nn.ReLU(inplace=True)
        )

        # -------------------------------------------------- 4. 图像 + 时间 融合 & 回归主干
        fused_dim = self.feature_dim + self.time_embed_dim     # 512 + 32 = 544
        self.regressor = nn.Sequential(
            nn.Linear(fused_dim, 1024),
            nn.BatchNorm1d(1024),
            Mish(),
            nn.Dropout(dropout),

            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            Mish(),
            nn.Dropout(dropout),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            Mish(),
            nn.Dropout(dropout),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            Mish()
        )

        # -------------------------------------------------- 5. 多任务输出头
        self.aqi_head  = nn.Linear(256, 1)
        self.pm2_head  = nn.Linear(256, 1)
        self.pm10_head = nn.Linear(256, 1)

        self._init_weights()

    # ------------------------------------------------------ 权重初始化
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @torch.no_grad()            
    def _extract_clip(self, x):
        return self.clip_model.encode_image(x)

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        if x.shape[-2:] != (224, 224):
            x = nn.functional.interpolate(
                x, size=(224, 224), mode='bicubic', align_corners=False)

        with torch.no_grad():
            features = self._extract_clip(x)                  # (B,512)

        selected   = torch.relu(self.feature_selection(features.float()))
        aggregated = torch.relu(self.feature_aggregation(selected))  # (B,512)

        time_emb = self.time_encoder(t)                       # (B,32)

        fused = torch.cat([aggregated, time_emb], dim=1)       # (B,544)

        shared = self.regressor(fused)                        # (B,256)

        aqi  = self.aqi_head(shared).squeeze(1)    # (B,)
        pm2  = self.pm2_head(shared).squeeze(1)
        pm10 = self.pm10_head(shared).squeeze(1)

        return aqi, pm2, pm10
