"""Shared helpers: seeding, LR schedule, augmentation, 5-group split, event-level evaluation."""
import math, os, random
import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

FS = 100  # Hz -> 1 frame = 10 ms


def seed_everything(seed=113):
    random.seed(seed); os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True



def get_device(arg=None):
    if arg is not None:
        device = torch.device(arg)

        if device.type == "xpu" and not torch.xpu.is_available():
            raise RuntimeError("Intel XPU is unavailable")

        return device

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def cosine_with_warmup(optimizer, warmup, total, num_cycles=0.5):
    """Per-EPOCH schedule: linear warmup, then half-cosine to 0 (paper: 10 warmup epochs, 0.5 waves)."""
    def f(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup            # (repo used epoch/warmup -> LR=0 for the whole 1st epoch)
        prog = (epoch - warmup) / max(1, total - warmup)
        return max(0.0, 0.5 * (1 + math.cos(math.pi * num_cycles * 2 * prog)))
    return LambdaLR(optimizer, f)


# ---------------------------------------------------------------- augmentation (paper Eq. 1, 2)
def sigmoid(s):
    return 1.0 / (1.0 + math.exp(-s))


def gaussian_noise(X, s=-0.5, rng=None):
    """D_eps = 0.25 * sigma * N(0,1) * sigmoid(s) + D ; sigma = std of each axis inside the window."""
    rng = rng or np.random.default_rng()
    sigma = X.std(axis=1, keepdims=True)
    return (X + 0.25 * sigmoid(s) * sigma * rng.standard_normal(X.shape).astype(np.float32)).astype(np.float32)


def magnitude_scale(X, s=-0.5, shrink=True, rng=None):
    """D_mu = U(0.75,1.25) * sigmoid(s) * D  (one scalar per window).
    NOTE: taken literally, sigmoid(-0.5)=0.38 shrinks every window to ~38% amplitude. shrink=False
    keeps only the U(0.75,1.25) factor."""
    rng = rng or np.random.default_rng()
    u = rng.uniform(0.75, 1.25, size=(len(X), 1, 1)).astype(np.float32)
    return (X * u * (sigmoid(s) if shrink else 1.0)).astype(np.float32)


def build_train_set(X, y, seed=0, oversample=6, s=-0.5, mag_shrink=True):
    """Oversample pre-impact windows x6 (total copies), then [original ; noisy ; magnitude-scaled]."""
    rng = np.random.default_rng(seed)
    X0, X1 = X[y == 0], X[y == 1]
    Xb = np.concatenate([X0, np.tile(X1, (oversample, 1, 1))]).astype(np.float32)
    yb = np.concatenate([np.zeros(len(X0), np.int64), np.ones(len(X1) * oversample, np.int64)])
    Xa = np.concatenate([Xb, gaussian_noise(Xb, s, rng), magnitude_scale(Xb, s, mag_shrink, rng)])
    return Xa, np.concatenate([yb, yb, yb])


def to_net_input(X):
    """(N,50,9) -> (N,1,9,50) float32 tensor layout used by both models."""
    return np.ascontiguousarray(X.transpose(0, 2, 1)[:, None], dtype=np.float32)


# ---------------------------------------------------------------- leave-one-group-out split
def make_folds(subjects, n_groups=5, seed=0, fall_subjects=()):
    """Split subjects into n_groups. Subjects who performed falls are spread evenly across groups first
    (SisFall: most elderly did ADLs only, so a plain random split could leave a fold with almost no falls)."""
    subs = sorted(set(int(s) for s in subjects))
    fs = set(int(s) for s in fall_subjects)
    fall = [s for s in subs if s in fs]
    other = [s for s in subs if s not in fs]
    rng = np.random.default_rng(seed)
    fg = np.array_split(rng.permutation(np.array(fall, dtype=np.int64)), n_groups)
    og = np.array_split(rng.permutation(np.array(other, dtype=np.int64)), n_groups)
    return [sorted(int(v) for v in list(f) + list(o)) for f, o in zip(fg, og)]


def fold_roles(folds, k):
    """test = group k; teacher pre-training = next 2 groups; student training = last 2 groups."""
    n = len(folds)
    return {'test': folds[k], 'teacher': folds[(k + 1) % n] + folds[(k + 2) % n],
            'student': folds[(k + 3) % n] + folds[(k + 4) % n]}


def subset(d, prefix, subjects):
    m = np.isin(d[f'{prefix}_subj'], subjects)
    return {key: d[f'{prefix}_{key}'][m] for key in ('X', 'y', 'subj', 'inst', 'end', 'impact')}


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(model, X_net, device, bs=2048):
    model.eval()
    out = [model(torch.from_numpy(X_net[i:i + bs]).to(device)).argmax(1).cpu().numpy()
           for i in range(0, len(X_net), bs)]
    return np.concatenate(out)


def _prf(TP, FP, TN, FN):
    d = lambda a, b: a / b if b else 0.0
    prec, rec = d(TP, TP + FP), d(TP, TP + FN)
    return dict(acc=d(TP + TN, TP + TN + FP + FN), prec=prec, rec=rec, spec=d(TN, TN + FP),
                f1=d(2 * prec * rec, prec + rec), TP=int(TP), FP=int(FP), TN=int(TN), FN=int(FN))


def evaluate_events(preds, d):
    """Paper Sec. 3.3: a FALL instance is one TP if >=1 of its pre-impact windows is flagged, else one FN.
    Every ADL window is its own TN/FP. Lead time = (impact frame - end of first flagged window) * 10 ms."""
    y = d['y']
    adl = y == 0
    TN, FP = int((preds[adl] == 0).sum()), int((preds[adl] == 1).sum())
    TP = FN = 0; leads = []
    for i in np.unique(d['inst'][y == 1]):
        m = (d['inst'] == i) & (y == 1)
        order = np.argsort(d['end'][m]); p, e = preds[m][order], d['end'][m][order]
        if p.any():
            TP += 1; leads.append(max(0, d['impact'][m][0] - e[p.argmax()]) * 1000.0 / FS)
        else:
            FN += 1
    res = _prf(TP, FP, TN, FN)
    res['lead_ms_mean'] = float(np.mean(leads)) if leads else float('nan')
    res['lead_ms_std'] = float(np.std(leads)) if leads else float('nan')
    # plain window-level numbers too (every window counted individually)
    res['window_level'] = _prf(int(((preds == 1) & (y == 1)).sum()), int(((preds == 1) & (y == 0)).sum()),
                               int(((preds == 0) & (y == 0)).sum()), int(((preds == 0) & (y == 1)).sum()))
    return res


def fmt(res):
    return (f"Acc {res['acc']*100:.2f} | Prec {res['prec']*100:.2f} | Rec {res['rec']*100:.2f} | "
            f"Spec {res['spec']*100:.2f} | F1 {res['f1']*100:.2f} | Lead {res['lead_ms_mean']:.1f}±{res['lead_ms_std']:.1f} ms")


def profile(model, device, n_axes=9, mcu_mflops=11.4):
    """Params + MACs (torch FlopCounter, includes attention matmuls) + estimated ms on the paper's STM32L476."""
    from torch.utils.flop_counter import FlopCounterMode
    n = sum(p.numel() for p in model.parameters())
    model.eval()
    x = torch.randn(1, 1, n_axes, 50, device=device)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    macs = fc.get_total_flops() / 2
    return dict(params=n, macs=macs, est_ms=macs / (mcu_mflops * 1e6) * 1000)