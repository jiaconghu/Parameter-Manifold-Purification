'''
copy from https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/vit.py
'''
import torch
from torch import nn

from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import numpy as np

# helpers

def pair(t):
    return t if isinstance(t, tuple) else (t, t)


# classes
class MyIdentity(nn.Identity):
    def __init__(self):
        super().__init__()


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)  # b, n+1, d

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        self.my_identity = MyIdentity()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        # 独立的线性层
        self.to_q = nn.Linear(dim, inner_dim, bias=False)  # 生成 q
        self.to_k = nn.Linear(dim, inner_dim, bias=False)  # 生成 k
        self.to_v = nn.Linear(dim, inner_dim, bias=False)  # 生成 v

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        # 分别计算 q, k, v
        q = rearrange(self.to_q(x), 'b n (h d) -> b h n d', h=self.heads)  # b, h, n+1, d_h
        k = rearrange(self.to_k(x), 'b n (h d) -> b h n d', h=self.heads)  # b, h, n+1, d_h
        v = rearrange(self.to_v(x), 'b n (h d) -> b h n d', h=self.heads)  # b, h, n+1, d_h

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # b, h, n+1, n+1

        attn = self.attend(dots)  # b, h, n+1, n+1

        attn = self.my_identity(attn)

        attn = self.dropout(attn)

        out = torch.matmul(attn, v)  # b, h, n+1, d_h

        out = rearrange(out, 'b h n d -> b n (h d)')  # b, n+1, (h * d_h)
        return self.to_out(out)  # b, n+1, d


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x  # residual
            x = ff(x) + x
        return x  # b, n+1, d


class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool='cls', channels=3,
                 dim_head=64, dropout=0.1, emb_dropout=0.1):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)  # n
        patch_dim = channels * patch_height * patch_width
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))  # 1, n+1, d
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        # self.to_latent = nn.Identity()

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, img):
        x = self.to_patch_embedding(img)  # b, n, d
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)  # b, 1, d
        x = torch.cat((cls_tokens, x), dim=1)  # b, n+1, d
        x += self.pos_embedding[:, :(n + 1)]  # b, n+1, d
        x = self.dropout(x)  # b, n+1, d

        x = self.transformer(x)  # b, n+1, d

        x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]  # b, 1, d

        # x = self.to_latent(x)
        return self.mlp_head(x)  # n, c