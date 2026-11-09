"""Step 1 - build windowed KFall data (young adults + optional elderly set).

Layouts handled (CSVs are searched recursively under --kfall_root):
  young : .../SA06/SA06T20R01.csv   (or ..._lpms1.csv)   + labels  .../SA06_label.xlsx
          (Task Code (Task ID), Description, Trial ID, Fall_onset_frame, Fall_impact_frame)
  elder : .../SE11/S11T01R01_lpms1.csv                   (no labels, ADL only -> used as ADL trials)
Each CSV: TimeStamp(s), FrameCounter, 3x acc (g), 3x gyro (deg/s), 3x Euler (deg).
Tasks T20-T34 are the 15 fall types (young only); every other task is an ADL.
Subject ids: young SAnn -> nn, elderly SEnn -> 100+nn (the two groups reuse the same numbers).

--channels 9 : acc + gyro + Euler (paper)     --channels 6 : acc + gyro only (no Euler / no magnetometer fusion)
Default reproduces the paper's young-adult data; add --include_elder to add the elderly ADL recordings
(they only add ADL windows, useful for judging false alarms - paper test counts are young-only).

Output: one .npz with TRAIN windows and TEST windows for all subjects (the 5-group split is done later,
per fold, in the training scripts, so no subject ever appears in two roles).
"""
import argparse, re, glob, os, collections
import numpy as np, pandas as pd

WIN, STRIDE, MIN_OVER = 50, 10, 5          # 50 frames (0.5 s), stride 10 frames, >5 frames past onset
FALL_TASKS = range(20, 35)
NAME = re.compile(r'^S([AE]?)(\d+)T(\d+)R(\d+)', re.I)   # SA06T20R01.csv | S11T01R01_lpms1.csv


def load_labels(label_dir):
    """-> {(subject, task, trial): (onset_frame, impact_frame)}"""
    lab = {}
    for f in sorted(glob.glob(os.path.join(label_dir, '*.xlsx'))):
        subj = int(re.search(r'S[AE]?(\d+)', os.path.basename(f), re.I).group(1))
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


def read_trial(path, channels):
    """-> frame_counter, (T, channels) float32 [acc g, gyro deg/s, (euler deg)], column names."""
    df = pd.read_csv(path)
    fc = df['FrameCounter'].to_numpy() if 'FrameCounter' in df.columns else np.arange(len(df))
    drop = [c for c in ('TimeStamp(s)', 'FrameCounter') if c in df.columns]
    if not drop and df.shape[1] == 11:                       # unnamed/renamed header: first two are time + frame
        drop = list(df.columns[:2])
    sens = df.drop(columns=drop)
    if sens.shape[1] != 9:
        raise ValueError(f'{path}: expected 9 sensor columns (acc, gyro, euler), got {list(sens.columns)}')
    return fc, sens.to_numpy(np.float32)[:, :channels], list(sens.columns)


def kfall_trials(a):
    labels = {}
    label_files = glob.glob(os.path.join(a.kfall_root, '**', '*_label.xlsx'), recursive=True)
    for d_ in sorted({os.path.dirname(f) for f in label_files}):
        labels.update(load_labels(d_))
    print(f'label files: {len(label_files)} | labelled fall trials: {len(labels)}')

    # collect csvs, one file per (group, subject, task, trial) - prefer the --sensor tag if several exist
    chosen, dup = {}, 0
    for f in sorted(glob.glob(os.path.join(a.kfall_root, '**', '*.csv'), recursive=True)):
        m = NAME.search(os.path.basename(f))
        if not m:
            continue
        grp, subj, task, trial = m.group(1).upper(), *map(int, m.groups()[1:])
        elder = grp == 'E' or os.path.basename(os.path.dirname(f)).upper().startswith('SE')
        key = (elder, subj, task, trial)
        if key in chosen:
            dup += 1
            if a.sensor and a.sensor in os.path.basename(f):
                chosen[key] = f
        else:
            chosen[key] = f
    n = collections.Counter(); first = True
    for (elder, subj, task, trial), f in sorted(chosen.items()):
        if elder and not a.include_elder:
            continue
        fc, x, cols = read_trial(f, a.channels)
        if first:
            print(f'first file {os.path.basename(f)}: {len(x)} rows, columns -> {cols}'); first = False
        sid = subj + (100 if elder else 0)
        if elder:
            if task in FALL_TASKS:                          # no labels exist for elderly -> cannot use
                n['elder_fall_task_skipped'] += 1; continue
            n['elder_adl'] += 1
            yield dict(x=x, subj=sid, fall=False, onset=-1, impact=-1); continue
        if task not in FALL_TASKS:
            n['young_adl'] += 1
            yield dict(x=x, subj=sid, fall=False, onset=-1, impact=-1); continue
        if (subj, task, trial) not in labels:
            n['young_fall_no_label'] += 1; continue
        on, im = (frame_to_row(fc, v, a.label_by_row) for v in labels[(subj, task, trial)])
        n['young_fall'] += 1
        yield dict(x=x, subj=sid, fall=True, onset=on, impact=im)
    print(dict(n), f'| duplicate sensor files seen: {dup}')


def main(a):
    out = windows_from_trials(kfall_trials(a), a.seed)
    np.savez_compressed(a.out, **out)
    report(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--kfall_root', required=True)
    p.add_argument('--out', default='kfall_windows.npz')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--channels', type=int, choices=(6, 9), default=9, help='9 = acc+gyro+Euler, 6 = acc+gyro')
    p.add_argument('--include_elder', action='store_true', help='also use the elderly ADL recordings (SE folders)')
    p.add_argument('--sensor', default='lpms1', help='preferred sensor tag when a trial has several files')
    p.add_argument('--label_by_row', action='store_true',
                   help='treat label frames as raw row indices instead of FrameCounter values')
    main(p.parse_args())
