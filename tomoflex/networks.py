"""Inference architectures with the original TomoFlex checkpoint keys."""

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.n1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.n2 = nn.LayerNorm(width)
        self.ff1 = nn.Linear(width, width * 4)
        self.ff2 = nn.Linear(width * 4, width)
        self.mod = nn.Linear(width, width * 6)
        self.heads = heads

    def forward(self, x, context, token_mask):
        s1, b1, g1, s2, b2, g2 = self.mod(F.silu(context)).chunk(6, -1)
        y = self.n1(x) * (1 + s1[:, None]) + b1[:, None]
        batch, length, width = y.shape
        qkv = self.qkv(y).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=token_mask[:, None, None, :])
        y = y.transpose(1, 2).reshape(batch, length, width)
        x = x + g1[:, None] * self.proj(y)
        y = self.n2(x) * (1 + s2[:, None]) + b2[:, None]
        return x + g2[:, None] * self.ff2(F.gelu(self.ff1(y), approximate="tanh"))


class ElevationDiT(nn.Module):
    """4.83M single-forward endpoint student taking normalized adjoint features."""

    bins = 100

    def __init__(self, width=256, layers=4, heads=8):
        super().__init__()
        self.height = nn.Linear(1, width)
        self.adjoint_embed = nn.Linear(3, width, bias=False)
        self.pos = nn.Parameter(torch.zeros(1, self.bins, width))
        self.time = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 1)

    def forward(self, adjoint):
        count = adjoint.shape[0]
        zeros = adjoint.new_zeros(count, self.bins, 1)
        time = adjoint.new_full((count, 1), 0.999)
        tokens = self.height(zeros) + self.pos + self.adjoint_embed(adjoint)
        context = self.time(time)
        valid = torch.ones((count, self.bins), dtype=torch.bool, device=adjoint.device)
        for block in self.blocks:
            tokens = block(tokens, context, valid)
        return self.output(self.norm(tokens))[..., 0]


class SpatialEncoder(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(4, width, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.down1 = nn.Sequential(nn.Conv2d(width, width * 2, 3, stride=2, padding=1), nn.GELU(),
                                   nn.Conv2d(width * 2, width * 2, 3, padding=1), nn.GELU())
        self.down2 = nn.Sequential(nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1), nn.GELU(),
                                   nn.Conv2d(width * 4, width * 4, 3, padding=1), nn.GELU())
        self.up1 = nn.Sequential(nn.Conv2d(width * 6, width * 2, 3, padding=1), nn.GELU())
        self.up2 = nn.Sequential(nn.Conv2d(width * 3, width, 3, padding=1), nn.GELU())
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x, return_features=False):
        a = self.stem(x)
        b = self.down1(a)
        c = self.down2(b)
        d = self.up1(torch.cat((F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b), dim=1))
        features = self.up2(torch.cat((F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False), a), dim=1))
        out = self.head(features)
        return (out, features) if return_features else out


class SupportHead(nn.Module):
    def __init__(self, profile_channels=7):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 16))
        self.net = nn.Sequential(
            nn.Conv1d(profile_channels + 16, 48, 5, padding=2), nn.GELU(),
            nn.Conv1d(48, 48, 5, padding=2), nn.GELU(),
            nn.Conv1d(48, 1, 1),
        )

    def forward(self, profiles, spatial):
        context = self.context(spatial.float())[:, :, None].expand(-1, -1, profiles.shape[-1])
        x = torch.cat((profiles.float(), context), dim=1)
        return self.net(x).squeeze(1)
