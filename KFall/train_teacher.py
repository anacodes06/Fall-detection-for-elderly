"""Step 2 - pre-train the ViT-tiny teacher on the 2 'teacher' subject groups of a fold."""
import argparse, time
import numpy as np, torch
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from models import ViT, FocalLoss
from utils_6 import (seed_everything, get_device, cosine_with_warmup, make_folds, fold_roles, subset,
                   build_train_set, to_net_input, predict, evaluate_events, fmt, profile)


def main(a):
    seed_everything(a.seed); dev = get_device(a.device)
    print("Training device:", dev)

    if dev.type == "xpu":
        print("GPU:", torch.xpu.get_device_name(0))
    d = np.load(a.data)
    n_axes = int(d['tr_X'].shape[2])                      # 9 for KFall, 6 for SisFall (acc+gyro)
    fall_subj = np.unique(d['tr_subj'][d['tr_y'] == 1])
    folds = make_folds(np.concatenate([d['tr_subj'], d['te_subj']]), 5, a.split_seed, fall_subj)
    roles = fold_roles(folds, a.fold)
    print(f'fold {a.fold}: {roles}')
    tr, te = subset(d, 'tr', roles['teacher']), subset(d, 'te', roles['test'])

    mean = std = None
    if a.normalize:     # optional (NOT in the paper): per-axis z-score from raw teacher+student training windows
        base = subset(d, 'tr', roles['teacher'] + roles['student'])['X']
        mean, std = base.mean((0, 1)).astype(np.float32), (base.std((0, 1)) + 1e-6).astype(np.float32)

    Xtr, ytr = build_train_set(tr['X'], tr['y'], a.seed, mag_shrink=not a.mag_no_shrink)
    Xte = te['X']
    if a.normalize:
        Xtr, Xte = (Xtr - mean) / std, (Xte - mean) / std
    Xtr, Xte = to_net_input(Xtr), to_net_input(Xte)
    print(f'train windows {len(ytr)} (pre-impact {int(ytr.sum())}) | test windows {len(te["y"])}')

    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=a.bs, shuffle=True, drop_last=True)
    arch = dict(patch_len=a.patch_len, dim=a.dim, depth=a.depth, heads=a.heads, mlp_dim=a.mlp_dim,
                dropout=a.dropout, emb_dropout=a.emb_dropout)
    model = ViT(n_axes=n_axes, **arch).to(dev)
    print('teacher:', profile(model, dev, n_axes))
    opt = AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = cosine_with_warmup(opt, a.warmup, a.epochs)
    crit = FocalLoss(alpha=(1 - a.focal_alpha_fall, a.focal_alpha_fall), gamma=a.focal_gamma).to(dev)

    for ep in range(a.epochs):
        model.train(); t0 = time.time(); losses = []
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); losses.append(loss.item())
        sched.step()
        msg = f'ep {ep+1:3d}/{a.epochs} | loss {np.mean(losses):.4f} | {time.time()-t0:.1f}s'
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:     # monitoring only - nothing is selected on test
            msg += ' | test ' + fmt(evaluate_events(predict(model, Xte, dev), te))
        print(msg)

    torch.save({'model': model.state_dict(), 'fold': a.fold, 'roles': roles, 'n_axes': n_axes, 'arch': arch, 'args': vars(a),
                'mean': None if mean is None else torch.from_numpy(mean),
                'std': None if std is None else torch.from_numpy(std)}, a.out)
    print('saved', a.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='kfall_windows.npz')
    p.add_argument('--fold', type=int, default=0, choices=range(5))
    p.add_argument('--out', default='teacher_fold0.pt')
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--bs', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--eval_every', type=int, default=5)
    p.add_argument('--seed', type=int, default=113)
    p.add_argument('--split_seed', type=int, default=0)
    p.add_argument('--device', default=None)
    p.add_argument('--normalize', action='store_true')
    p.add_argument('--mag_no_shrink', action='store_true')
    g = p.add_argument_group('tunable hyperparameters (defaults = paper / previous runs)')
    g.add_argument('--wd', type=float, default=0.001, help='AdamW weight decay')
    g.add_argument('--warmup', type=int, default=15, help='LR warmup epochs')
    g.add_argument('--dropout', type=float, default=0.4, help='ViT dropout')
    g.add_argument('--emb_dropout', type=float, default=0.3, help='ViT embedding dropout')
    g.add_argument('--patch_len', type=int, default=25, help='frames per patch (must divide 50)')
    g.add_argument('--dim', type=int, default=96, help='ViT hidden size')
    g.add_argument('--depth', type=int, default=3, help='ViT layers')
    g.add_argument('--heads', type=int, default=3, help='ViT attention heads')
    g.add_argument('--mlp_dim', type=int, default=384, help='ViT MLP size')
    g.add_argument('--focal_alpha_fall', type=float, default=0.75, help='focal weight of the fall class (ADL gets 1 - this)')
    g.add_argument('--focal_gamma', type=float, default=2.0)
    main(p.parse_args())