"""Step 3 - distil the frozen teacher into the 1D-CNN student on the 2 'student' groups of a fold.
Loss = (1-beta) * Focal(student, labels) + beta * T^2 * KL(teacher || student),  beta: 1 -> ~0 linearly."""
import argparse, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from models import ViT, CNN1D, FocalLoss
from utils_6 import (seed_everything, get_device, cosine_with_warmup, make_folds, fold_roles, subset,
                   build_train_set, to_net_input, predict, evaluate_events, fmt, profile)


def main(a):
    seed_everything(a.seed); dev = get_device(a.device)
    d = np.load(a.data)
    ck = torch.load(a.teacher, map_location=dev)
    assert ck['fold'] == a.fold, 'teacher checkpoint was trained for a different fold'
    n_axes = int(d['tr_X'].shape[2])
    assert ck['n_axes'] == n_axes, f"teacher was trained with {ck['n_axes']} axes, data has {n_axes}"
    fall_subj = np.unique(d['tr_subj'][d['tr_y'] == 1])
    folds = make_folds(np.concatenate([d['tr_subj'], d['te_subj']]), 5, a.split_seed, fall_subj)
    roles = fold_roles(folds, a.fold)
    tr, te = subset(d, 'tr', roles['student']), subset(d, 'te', roles['test'])

    Xtr, ytr = build_train_set(tr['X'], tr['y'], a.seed, mag_shrink=not a.mag_no_shrink)
    Xte = te['X']
    if ck['mean'] is not None:
        mean, std = ck['mean'].cpu().numpy(), ck['std'].cpu().numpy()   # ckpt is loaded onto the GPU (map_location)
        Xtr, Xte = (Xtr - mean) / std, (Xte - mean) / std
    Xtr, Xte = to_net_input(Xtr), to_net_input(Xte)
    print(f'train windows {len(ytr)} (pre-impact {int(ytr.sum())}) | test windows {len(te["y"])}')

    teacher = ViT(n_axes=n_axes, **ck.get('arch', {})).to(dev)      # architecture stored by train_teacher.py
    sd = dict(ck['model'])
    # the positional-embedding parameter is called 'pos' in some versions of models.py and 'pos_embedding'
    # in others: rename the checkpoint key to whichever name THIS models.py uses
    model_keys = set(teacher.state_dict().keys())
    for a_, b_ in (('pos', 'pos_embedding'), ('pos_embedding', 'pos')):
        if a_ in sd and a_ not in model_keys and b_ in model_keys:
            sd[b_] = sd.pop(a_)
    teacher.load_state_dict(sd)
    teacher.eval()                                    # (repo left it in train mode -> dropout noise in soft labels)
    for p_ in teacher.parameters():
        p_.requires_grad_(False)
    if a.report_teacher:
        print('teacher test:', fmt(evaluate_events(predict(teacher, Xte, dev), te)))

    arch = dict(dim=a.filters, k=a.kernel, hidden=a.hidden, p=a.dropout)
    student = CNN1D(in_ch=n_axes, **arch).to(dev)
    print('student:', profile(student, dev, n_axes))
    opt = AdamW(student.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = cosine_with_warmup(opt, a.warmup, a.epochs)
    focal, T = FocalLoss(alpha=(1 - a.focal_alpha_fall, a.focal_alpha_fall), gamma=a.focal_gamma).to(dev), a.T
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=a.bs, shuffle=True, drop_last=True)

    for ep in range(a.epochs):
        student.train()                               # (repo never switched back to train() after evaluate())
        beta = 0.0 if a.no_kd else a.beta_start - (a.beta_start - a.beta_end) * ep / a.epochs
        t0 = time.time(); losses = []
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            with torch.no_grad():
                p_t = F.softmax(teacher(x) / T, dim=1)
            logits = student(x)
            l_kd = F.kl_div(F.log_softmax(logits / T, dim=1), p_t, reduction='batchmean') * T * T
            loss = (1 - beta) * focal(logits, y) + beta * l_kd
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            opt.step(); losses.append(loss.item())
        sched.step()
        msg = f'ep {ep+1:3d}/{a.epochs} | beta {beta:.2f} | loss {np.mean(losses):.4f} | {time.time()-t0:.1f}s'
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            msg += ' | test ' + fmt(evaluate_events(predict(student, Xte, dev), te))
        print(msg)

    res = evaluate_events(predict(student, Xte, dev), te)
    print('FINAL student (event-level):', fmt(res)); print('window-level:', res['window_level'])
    torch.save({'model': student.state_dict(), 'fold': a.fold, 'n_axes': n_axes, 'arch': arch, 'args': vars(a)}, a.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='kfall_windows.npz')
    p.add_argument('--teacher', default='teacher_fold0.pt')
    p.add_argument('--fold', type=int, default=0, choices=range(5))
    p.add_argument('--out', default='student_fold0.pt')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--bs', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--T', type=float, default=1.0)
    p.add_argument('--eval_every', type=int, default=5)
    p.add_argument('--seed', type=int, default=113)
    p.add_argument('--split_seed', type=int, default=0)
    p.add_argument('--device', default=None)
    p.add_argument('--no_kd', action='store_true', help='train the plain Lightweight-CNN baseline (beta=0)')
    p.add_argument('--report_teacher', action='store_true')
    p.add_argument('--mag_no_shrink', action='store_true')
    g = p.add_argument_group('tunable hyperparameters (defaults = paper / previous runs)')
    g.add_argument('--wd', type=float, default=0.01, help='AdamW weight decay')
    g.add_argument('--warmup', type=int, default=10, help='LR warmup epochs')
    g.add_argument('--dropout', type=float, default=0.1, help='CNN dropout')
    g.add_argument('--filters', type=int, default=64, help='CNN filters per conv block')
    g.add_argument('--kernel', type=int, default=3, help='CNN kernel size')
    g.add_argument('--hidden', type=int, default=64, help='CNN MLP hidden size')
    g.add_argument('--focal_alpha_fall', type=float, default=0.75, help='focal weight of the fall class (ADL gets 1 - this)')
    g.add_argument('--focal_gamma', type=float, default=2.0)
    g.add_argument('--beta_start', type=float, default=1.0, help='KD weight at epoch 0 (linear schedule)')
    g.add_argument('--beta_end', type=float, default=0.0, help='KD weight reached at the last epoch')
    main(p.parse_args())