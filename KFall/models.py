"""PreFallKD models: ViT-tiny teacher, lightweight 1D-CNN student, focal loss.

Teacher architecture is from the paper (Sec. 2.2): 3 layers, 3 heads, hidden 64, MLP 256,
dropout 0.2, patch = 10 frames x 3 axes  ->  251,010 parameters (matches Table 2).
Input to both models: (B, 1, 9, 50)  = (batch, 1, axes, frames).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


# ----------------------------------------------------------------------------- ViT teacher
class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm, self.fn = nn.LayerNorm(dim), fn

    def forward(self, x):
        return self.fn(self.norm(x))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        inner = heads * dim_head
        self.heads, self.scale = heads, dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x):
        q, k, v = rearrange(self.to_qkv(x), 'b n (qkv h d) -> qkv b h n d', qkv=3, h=self.heads)
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.to_out(rearrange(attn @ v, 'b h n d -> b n (h d)'))


class ViT(nn.Module):
    def __init__(self, *, n_axes=9, win_len=50, patch_axes=3, patch_len=10, num_classes=2,
                 dim=64, depth=3, heads=3, mlp_dim=256, dim_head=64, dropout=0.2, emb_dropout=0.2):
        super().__init__()
        assert n_axes % patch_axes == 0 and win_len % patch_len == 0
        n_patches = (n_axes // patch_axes) * (win_len // patch_len)          # 3 * 5 = 15
        self.to_patch = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_axes, p2=patch_len),
            nn.Linear(patch_axes * patch_len, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, n_patches + 1, dim))
        self.emb_drop = nn.Dropout(emb_dropout)
        self.layers = nn.ModuleList([nn.ModuleList([
            PreNorm(dim, Attention(dim, heads, dim_head, dropout)),
            PreNorm(dim, FeedForward(dim, mlp_dim, dropout))]) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def forward(self, x):
        x = self.to_patch(x)
        cls = repeat(self.cls_token, '1 n d -> b n d', b=x.shape[0])
        x = self.emb_drop(torch.cat((cls, x), dim=1) + self.pos_embedding)
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.head(x[:, 0])                                           # logits


# ----------------------------------------------------------------------------- CNN student
class CNN1D(nn.Module):
    """2 x [Conv1d(k=3) -> BN -> PReLU -> MaxPool(2) -> Dropout(0.1)] + MLP(PReLU)."""

    def __init__(self, in_ch=9, win_len=50, dim=64, k=3, hidden=64, num_classes=2, p=0.1):
        super().__init__()
        self.in_ch, self.win_len = in_ch, win_len

        def block(cin):
            return nn.Sequential(nn.Conv1d(cin, dim, k), nn.BatchNorm1d(dim), nn.PReLU(),
                                 nn.MaxPool1d(2), nn.Dropout(p))
        self.conv1, self.conv2 = block(in_ch), block(dim)
        L = ((win_len - k + 1) // 2 - k + 1) // 2                           # 50 -> 24 -> 11
        self.fc = nn.Sequential(nn.Linear(dim * L, hidden), nn.PReLU(), nn.Linear(hidden, num_classes))

    def forward(self, x):
        x = x.reshape(x.shape[0], self.in_ch, self.win_len)                 # (B,1,9,50) -> (B,9,50)
        x = self.conv2(self.conv1(x))
        return self.fc(x.flatten(1))                                        # logits


# ----------------------------------------------------------------------------- focal loss

class FocalLoss(nn.Module):
    """Focal loss with per-class weights."""

    def __init__(self, alpha=(0.25, 0.75), gamma=2.0):
        super().__init__()
        self.register_buffer(
            'alpha',
            torch.tensor(alpha, dtype=torch.float32)
        )
        self.gamma = gamma
        # In __init__
        self.alpha_adl = float(alpha[0])
        self.alpha_fall = float(alpha[1])

    def forward(self, logits, target):
        target = target.long()

        logp_all = F.log_softmax(logits, dim=1)

        logp = logp_all.gather(
            1, target.unsqueeze(1)
        ).squeeze(1)

        p = logp.exp()

        # Avoid alpha[target] indexing on XPU
        alpha_t = (
            (target == 0).float() * self.alpha[0]
            + (target == 1).float() * self.alpha[1]
        )

        loss = -alpha_t * (1 - p).pow(self.gamma) * logp

        return loss.mean()



def count_params(m):
    return sum(p.numel() for p in m.parameters())
