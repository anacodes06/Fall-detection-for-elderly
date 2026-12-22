"""Step 4 - choose the decision threshold on VALIDATION subjects, then report once on the test group.

Validation subjects = the groups the model being tuned did NOT train on:
    student -> the 'teacher' groups of the fold        teacher -> the 'student' groups of the fold
Example:
    python select_threshold.py --data kfall_windows.npz --fold 0 --model student --ckpt student_fold0.pt --norm_from teacher_fold0.pt
"""
import argparse
import numpy as np, torch
from models import ViT, CNN1D
from utils_6 import get_device, make_folds, fold_roles, subset, to_net_input
from thresholds import pick_threshold, event_metrics, fmt


@torch.no_grad()
def probs(model, X, dev, bs=2048):
    model.eval()
    return np.concatenate([torch.softmax(model(torch.from_numpy(X[i:i + bs]).to(dev)), 1)[:, 1].double().cpu().numpy()
                           for i in range(0, len(X), bs)])


def main(a):
    dev = get_device(a.device)
    d = np.load(a.data); n_axes = int(d['tr_X'].shape[2])
    fall_subj = np.unique(d['tr_subj'][d['tr_y'] == 1])
    subjects = np.unique(np.concatenate([d['tr_subj'], d['te_subj']]))
    roles = fold_roles(make_folds(subjects, 5, a.split_seed, fall_subj), a.fold)
    val_subj = roles['teacher'] if a.model == 'student' else roles['student']
    val, test = subset(d, 'te', val_subj), subset(d, 'te', roles['test'])

    mean = std = None
    if a.norm_from:
        nk = torch.load(a.norm_from, map_location='cpu')
        if nk['mean'] is not None:
            mean, std = nk['mean'].numpy(), nk['std'].numpy()
    prep = lambda X: to_net_input(X if mean is None else (X - mean) / std)


    ck = torch.load(a.ckpt, map_location='cpu')

    # Extract state dictionary
    if 'model' in ck:
        sd = ck['model']
    else:
        sd = ck

    sd = dict(sd)

    if a.model == 'student':

    # Recover architecture from checkpoint
        sd = dict(ck['model'])
    
        filters = sd['conv1.0.weight'].shape[0]
        hidden = sd['fc.0.weight'].shape[0]
        in_ch = sd['conv1.0.weight'].shape[1]
        kernel_size = sd['conv1.0.weight'].shape[2]
    
        print("\nDetected Student Architecture:")
        print("Input channels:", in_ch)
        print("Filters:", filters)
        print("Hidden:", hidden)
        print("Kernel size:", kernel_size)
    
        model = CNN1D(
            in_ch=in_ch,
            dim=filters,
            hidden=hidden,
            k=kernel_size
        ).to(dev)

    else:

        # Teacher is ViT. Reconstruct its architecture.
        patch_axes = 3
        win_len = int(d['tr_X'].shape[1])

        if 'cls_token' not in sd:
            raise ValueError(
                "Expected a ViT checkpoint, but cls_token is missing. "
                "Check --model and --ckpt."
            )

        dim = sd['cls_token'].shape[-1]
        patch_input_dim = sd['to_patch.1.weight'].shape[1]
        patch_len = patch_input_dim // patch_axes

        actual_patches = sd['pos_embedding'].shape[1] - 1
        expected_patches = (
            (n_axes // patch_axes) * (win_len // patch_len)
        )

        if actual_patches != expected_patches:
            raise ValueError("ViT patch configuration mismatch.")

        layer_indices = [
            int(k.split('.')[1])
            for k in sd
            if k.startswith('layers.')
            and k.split('.')[1].isdigit()
        ]

        depth = max(layer_indices) + 1
        mlp_dim = sd['layers.0.1.fn.net.0.weight'].shape[0]

        dim_head = 64
        qkv_dim = sd['layers.0.0.fn.to_qkv.weight'].shape[0]
        heads = qkv_dim // (3 * dim_head)

        model = ViT(
            n_axes=n_axes,
            win_len=win_len,
            patch_axes=patch_axes,
            patch_len=patch_len,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            dim_head=dim_head
        ).to(dev)

    # Strict loading: all model parameters must match.
    model.load_state_dict(sd, strict=True)

    print(f"Successfully loaded {a.model} checkpoint.")
    print(f"Device: {dev}")


    keys = set(model.state_dict().keys())
    for x_, y_ in (
        ('pos', 'pos_embedding'),
        ('pos_embedding', 'pos')
    ):
        if x_ in sd and x_ not in keys and y_ in keys:
            sd[y_] = sd.pop(x_)
    model.load_state_dict(sd)
    pv, pt = probs(model, prep(val['X']), dev), probs(model, prep(test['X']), dev)
    t = pick_threshold(pv, val, a.max_fpr)
    print(f'validation subjects {val_subj} | test subjects {roles["test"]}')
    print(f'chosen on validation (ADL false-alarm rate <= {a.max_fpr:.1%}): thr = {t:.4f}')
    print('VALIDATION @ chosen :', fmt(event_metrics(pv, val, t)))
    print('TEST @ chosen       :', fmt(event_metrics(pt, test, t)))
    print('TEST @ 0.5 (default):', fmt(event_metrics(pt, test, 0.5)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='kfall_windows.npz'); 
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--model', choices=('student', 'teacher'), default='student')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--norm_from', default=None, help='teacher checkpoint holding the --normalize statistics (if used)')
    p.add_argument('--max_fpr', type=float, default=0.01, help='allowed false-alarm rate on ADL windows')
    p.add_argument('--split_seed', type=int, default=0); p.add_argument('--device', default=None)
    main(p.parse_args())
