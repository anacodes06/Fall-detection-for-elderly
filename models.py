import torch, torch.nn as nn, torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

class PreNorm(nn.Module):
    def __init__(s, dim, fn): super().__init__(); s.norm, s.fn = nn.LayerNorm(dim), fn
    def forward(s, x): return s.fn(s.norm(x))

class FeedForward(nn.Module):
    def __init__(s, dim, hidden, p):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(p),
                              nn.Linear(hidden, dim), nn.Dropout(p))
    def forward(s, x): return s.net(x)

class Attention(nn.Module):
    def __init__(s, dim, heads, dim_head, p):
        super().__init__()
        inner = heads * dim_head
        s.heads, s.scale = heads, dim_head ** -0.5
        s.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        s.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(p))
    def forward(s, x):
        q, k, v = rearrange(s.to_qkv(x), 'b n (qkv h d) -> qkv b h n d', qkv=3, h=s.heads)
        a = ((q @ k.transpose(-2, -1)) * s.scale).softmax(-1)
        return s.to_out(rearrange(a @ v, 'b h n d -> b n (h d)'))

class ViT(nn.Module):  # paper config -> 251,010 params
    def __init__(s, n_axes=9, win_len=50, patch_axes=3, patch_len=10, num_classes=2,
                 dim=64, depth=3, heads=3, mlp_dim=256, dim_head=64, dropout=0.2, emb_dropout=0.2):
        super().__init__()
        n = (n_axes // patch_axes) * (win_len // patch_len)          # 15 patches
        s.to_patch = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_axes, p2=patch_len),
            nn.Linear(patch_axes * patch_len, dim))
        s.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        s.pos = nn.Parameter(torch.randn(1, n + 1, dim))
        s.drop = nn.Dropout(emb_dropout)
        s.layers = nn.ModuleList([nn.ModuleList([
            PreNorm(dim, Attention(dim, heads, dim_head, dropout)),
            PreNorm(dim, FeedForward(dim, mlp_dim, dropout))]) for _ in range(depth)])
        s.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))
    def forward(s, x):                                               # x: (B,1,9,50)
        x = s.to_patch(x)
        x = s.drop(torch.cat((repeat(s.cls_token, '1 n d -> b n d', b=len(x)), x), 1) + s.pos)
        for attn, ff in s.layers:
            x = attn(x) + x
            x = ff(x) + x
        return s.head(x[:, 0])

class CNN1D(nn.Module):  # student; hidden=64 -> 59,653 params (paper: 59,557)
    def __init__(s, in_ch=9, win=50, dim=64, k=3, hidden=64, nc=2, p=0.1):
        super().__init__()
        s.in_ch, s.win = in_ch, win
        blk = lambda c: nn.Sequential(nn.Conv1d(c, dim, k), nn.BatchNorm1d(dim), nn.PReLU(),
                                      nn.MaxPool1d(2), nn.Dropout(p))
        s.conv1, s.conv2 = blk(in_ch), blk(dim)
        L = ((win - k + 1) // 2 - k + 1) // 2                        # 11
        s.fc = nn.Sequential(nn.Linear(dim * L, hidden), nn.PReLU(), nn.Linear(hidden, nc))
    def forward(s, x):
        x = x.reshape(len(x), s.in_ch, s.win)
        return s.fc(s.conv2(s.conv1(x)).flatten(1))

class FocalLoss(nn.Module):
    def __init__(s, alpha=(0.25, 0.75), gamma=2.0):
        super().__init__()
        s.register_buffer('alpha', torch.tensor(alpha)); s.gamma = gamma
    def forward(s, logits, t):
        logp = F.log_softmax(logits, 1).gather(1, t.view(-1, 1)).squeeze(1)
        return (-s.alpha[t] * (1 - logp.exp()) ** s.gamma * logp).mean()