"""Extract the TEST-subject windows of one fold from a windows file (e.g. kfall_windows.npz).

Which subjects are the test subjects?  Only TEACHER checkpoints store the subject split ('roles').
Student checkpoints do not, so a student file alone gives KeyError: 'roles'.  This script therefore:
  1. uses ckpt['roles'] if the checkpoint has it (pass the fold's TEACHER checkpoint with --ckpt), else
  2. recomputes the split with utils.make_folds / fold_roles (same data, fold and split seed as in training) and
     prints the subjects so you can compare them with the 'test subjects' line printed by select_threshold.py.

Usage:
    python extract_fold_test.py --fold 3 --data kfall_windows.npz --ckpt t_fold3_final.pt --out fold3_test.npz
"""
import argparse
import numpy as np


def get_test_subjects(ckpt_path, fold, d, split_seed):
    ck = None
    if ckpt_path:
        import torch
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        if ck.get('fold', fold) != fold:
            raise SystemExit(f"{ckpt_path} is a fold-{ck.get('fold')} checkpoint, but --fold is {fold}")
        if 'roles' in ck:
            print(f'subject split taken from {ckpt_path}')
            return list(ck['roles']['test'])
        split_seed = ck.get('args', {}).get('split_seed', split_seed)       # student checkpoints keep the seed
        print(f"WARNING: {ckpt_path} has no 'roles' (student checkpoints do not store the split) - "
              f'recomputing it with split_seed={split_seed}.')
    else:
        print('no checkpoint given - recomputing the split.')
    from utils import make_folds, fold_roles                                  # same code as the training scripts
    fall_subj = np.unique(d['tr_subj'][d['tr_y'] == 1])
    subjects = np.concatenate([d['tr_subj'], d['te_subj']])
    try:
        folds = make_folds(subjects, 5, split_seed, fall_subj)
    except TypeError:                                                         # older utils.py without fall_subjects
        folds = make_folds(subjects, 5, split_seed)
    roles = fold_roles(folds, fold)
    print('recomputed test subjects:', roles['test'], '- must match the "test subjects" line of your training / '
          'select_threshold output for this fold, otherwise the split differs from the one used in training.')
    return list(roles['test'])


def main(a):
    d = np.load(a.data)
    test_subjects = get_test_subjects(a.ckpt, a.fold, d, a.split_seed)
    print('fold', a.fold, '| test subjects:', test_subjects)

    # merge the train/test arrays and drop duplicate windows (every window of 'te' also appears in 'tr')
    cat = lambda k: np.concatenate([d['tr_' + k], d['te_' + k]])
    X, y, subj, inst, end, impact = (cat(k) for k in ['X', 'y', 'subj', 'inst', 'end', 'impact'])
    te_keys = set(zip(d['te_subj'].tolist(), d['te_inst'].tolist(), d['te_end'].tolist()))
    key = np.stack([subj, inst, end], 1)
    _, keep = np.unique(key, axis=0, return_index=True)
    keep = np.sort(keep)
    X, y, subj, inst, end, impact = (arr[keep] for arr in (X, y, subj, inst, end, impact))

    # keep only the test subjects
    m = np.isin(subj, test_subjects)
    if not m.any():
        raise SystemExit('none of the test subjects occur in the data file - wrong --data or --fold?')
    Xt, yt, st, it, et, imt = X[m], y[m], subj[m], inst[m], end[m], impact[m]

    # Keep only the first 6 channels (assumes channels are on the last axis).
    # For example, with [ax, ay, az, gx, gy, gz, mx, my, mz], this drops magnetometer.
    if Xt.ndim < 2:
        raise SystemExit(f'expected window data with a channel dimension; got shape {Xt.shape}')
    if Xt.shape[-1] < 6:
        raise SystemExit(f'expected at least 6 channels; got {Xt.shape[-1]} in shape {Xt.shape}')
    Xt = Xt[..., :6]
    print('extracted window shape (6 channels):', Xt.shape)

    # protocol subset: windows in the file's 'te' array (ADL windows + the first 3 pre-impact windows per fall)
    proto = np.array([k in te_keys for k in zip(st.tolist(), it.tolist(), et.tolist())])

    print('all test windows     :', len(yt), '| pre-impact windows:', int(yt.sum()))
    print('protocol test windows:', int(proto.sum()), '| pre-impact windows:', int(yt[proto].sum()),
          '| fall events:', len(np.unique(it[proto & (yt == 1)])))
    np.savez(a.out, X=Xt, y=yt, subj=st, inst=it, end=et, impact=imt, proto=proto, test_subjects=np.array(test_subjects))
    print('saved', a.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fold', type=int, default=3)
    p.add_argument('--data', default='kfall_windows.npz')
    p.add_argument('--ckpt', default=None, help="the fold's TEACHER checkpoint (has 'roles'); a student checkpoint also works but triggers a recomputation")
    p.add_argument('--out', default=None, help='default: fold<k>_test.npz')
    p.add_argument('--split_seed', type=int, default=0)
    a = p.parse_args(); a.out = a.out or f'fold{a.fold}_test.npz'
    main(a)
