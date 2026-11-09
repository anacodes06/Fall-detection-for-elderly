"""Step 1 - build windowed KFall data.

Expected (original KFall layout):
  <kfall_root>/sensor_data/SA06/SA06T20R01.csv ...   (TimeStamp(s), FrameCounter, 3 acc, 3 gyro, 3 euler)
  <kfall_root>/label_data/SA06_label.xlsx            (Task Code (Task ID), Description, Trial ID,
                                                      Fall_onset_frame, Fall_impact_frame)
Tasks T20-T34 are the 15 fall types; every other task is an ADL.

Output: one .npz with TRAIN windows and TEST windows for all subjects (the 5-group split is done later,
per fold, in the training scripts, so no subject ever appears in two roles).
"""
import argparse, re, glob, os
import numpy as np, pandas as pd

WIN, STRIDE, MIN_OVER = 50, 10, 5          # 50 frames (0.5 s), stride 10 frames, >5 frames past onset
FALL_TASKS = range(20, 35)
NAME = re.compile(r'SA(\d+)T(\d+)R(\d+)', re.I)


def load_labels(label_dir):
    """-> {(subject, task, trial): (onset_frame, impact_frame)}"""
    lab = {}
    for f in sorted(glob.glob(os.path.join(label_dir, '*.xlsx'))):
        subj = int(re.search(r'SA(\d+)', os.path.basename(f), re.I).group(1))
        df = pd.read_excel(f, engine='openpyxl')
        df.columns = [str(c).strip() for c in df.columns]
        cols = {c.lower(): c for c in df.columns}
        task_c = next(c for l, c in cols.items() if l.startswith('task code'))
        trial_c = next(c for l, c in cols.items() if l.startswith('trial'))
        on_c = next(c for l, c in cols.items() if 'onset' in l)
        im_c = next(c for l, c in cols.items() if 'impact' in l)
        df[task_c] = df[task_c].ffill()                       # merged Excel cells -> forward fill
        for _, r in df.dropna(subset=[on_c, im_c]).iterrows():
            m = re.search(r'\((\d+)\)', str(r[task_c]))       # "F01 (20)" -> 20
            task = int(m.group(1)) if m else int(re.sub(r'\D', '', str(r[task_c])))
            lab[(subj, task, int(r[trial_c]))] = (int(r[on_c]), int(r[im_c]))
    return lab


def frame_to_row(fc, f, by_row):
    if by_row:
        return int(f)
    hit = np.flatnonzero(fc == f)
    return int(hit[0]) if len(hit) else int(f - fc[0])


def adl_windows(x, rng):
    """Split into 10 equal parts, take one RANDOM 50-frame window from each (paper Sec. 3.2)."""
    T, part, out = len(x), len(x) // 10, []
    if T < WIN:
        return out
    for j in range(10):
        lo = j * part
        lo = min(lo, T - WIN)                       # never let a window run past the end of the trial
        hi = max(lo, min(j * part + part - WIN, T - WIN))
        s = int(rng.integers(lo, hi + 1))
        out.append((x[s:s + WIN], s + WIN))
    return out


def windows_from_trials(trials, seed=0):
    """trials: iterable of dicts  {x:(T,C) float32 @100 Hz, subj:int, fall:bool, onset:int, impact:int}
    (onset/impact are ROW indices, only used when fall=True). Returns the .npz dict (tr_* / te_* arrays)."""
    rng = np.random.default_rng(seed)
    tr = {k: [] for k in ('X', 'y', 'subj', 'inst', 'end', 'impact')}
    te = {k: [] for k in tr}

    def add(store, w, y, subj, inst, end, impact):
        store['X'].append(w); store['y'].append(y); store['subj'].append(subj)
        store['inst'].append(inst); store['end'].append(end); store['impact'].append(impact)

    for inst_id, t in enumerate(trials, start=1):
        x, subj = t['x'], t['subj']
        if not t['fall']:                                       # ---- ADL trial
            for w, e in adl_windows(x, rng):
                for st in (tr, te):
                    add(st, w, 0, subj, inst_id, e, -1)
            continue
        on, im = t['onset'], t['impact']
        # training: slide from the start up to the impact moment
        for s in range(0, len(x) - WIN + 1, STRIDE):
            e = s + WIN
            if e > im:
                break
            if e < on:
                add(tr, x[s:e], 0, subj, inst_id, e, im)        # still before the fall -> ADL
            elif e - on >= MIN_OVER:
                add(tr, x[s:e], 1, subj, inst_id, e, im)        # pre-impact fall window
        # testing: up to 10 early ADL windows + the FIRST 3 pre-impact windows (paper Sec. 3.2)
        for j in range(10):
            s = j * STRIDE; e = s + WIN
            if e < on and e <= len(x):
                add(te, x[s:e], 0, subj, inst_id, e, im)
        j0 = next((j for j in range(0, len(x)) if j * STRIDE + WIN - on >= MIN_OVER), None)
        if j0 is not None:
            for j in range(j0, j0 + 3):
                s = j * STRIDE; e = s + WIN
                if e <= min(len(x), im):
                    add(te, x[s:e], 1, subj, inst_id, e, im)

    out = {}
    for pre, st in (('tr', tr), ('te', te)):
        out[f'{pre}_X'] = np.stack(st['X']).astype(np.float32)
        for k in ('y', 'subj', 'inst', 'end', 'impact'):
            out[f'{pre}_{k}'] = np.asarray(st[k], dtype=np.int64)
    return out


def report(out):
    for pre in ('tr', 'te'):
        y = out[f'{pre}_y']
        print(f'{pre}: {len(y)} windows x {out[pre + "_X"].shape[1:]} | ADL {int((y==0).sum())} | pre-impact {int((y==1).sum())}')


def kfall_trials(a):
    labels = load_labels(os.path.join(a.kfall_root, 'label_data'))
    n_fall = n_skip = 0
    for f in sorted(glob.glob(os.path.join(a.kfall_root, 'sensor_data', '*', '*.csv'))):
        m = NAME.search(os.path.basename(f))
        if not m:
            continue
        subj, task, trial = map(int, m.groups())
        df = pd.read_csv(f)
        fc = df['FrameCounter'].to_numpy()
        x = df.drop(columns=['TimeStamp(s)', 'FrameCounter']).to_numpy(np.float32)   # (T, 9)
        assert x.shape[1] == 9, f'{f}: expected 9 sensor columns, got {x.shape[1]}'
        if task not in FALL_TASKS:
            yield dict(x=x, subj=subj, fall=False, onset=-1, impact=-1); continue
        if (subj, task, trial) not in labels:
            n_skip += 1; continue
        on, im = (frame_to_row(fc, v, a.label_by_row) for v in labels[(subj, task, trial)])
        n_fall += 1
        yield dict(x=x, subj=subj, fall=True, onset=on, impact=im)
    print(f'fall trials used: {n_fall} (skipped, no label: {n_skip})')


def main(a):
    out = windows_from_trials(kfall_trials(a), a.seed)
    np.savez_compressed(a.out, **out)
    report(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--kfall_root', required=True)
    p.add_argument('--out', default='kfall_windows.npz')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--label_by_row', action='store_true',
                   help='treat label frames as raw row indices instead of FrameCounter values')
    main(p.parse_args())
