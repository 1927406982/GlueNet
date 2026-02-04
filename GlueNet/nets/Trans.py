import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        # 输入形状转换 (B, C, H, W) → (H*W, B, C)
        B, C, H, W = x.shape
        x_flat = x.view(B, C, -1).permute(2, 0, 1)

        # 自注意力
        attn_out, _ = self.attn(x_flat, x_flat, x_flat)
        x = x_flat + attn_out
        x = self.norm1(x)

        # MLP
        mlp_out = self.mlp(x)
        x = x + mlp_out
        x = self.norm2(x)

        # 恢复形状
        return x.permute(1, 2, 0).view(B, C, H, W)
