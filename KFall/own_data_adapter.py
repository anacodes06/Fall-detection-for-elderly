"""Build training / validation / test windows from YOUR OWN IMU recordings, in the same .npz format as KFall/SisFall.

Recordings  (one CSV per recording, header row required, columns in any order, extra columns ignored):
    ax, ay, az   acceleration            (g, or m/s^2 with --acc_unit ms2)
    gx, gy, gz   angular velocity        (deg/s, or rad/s with --gyro_unit rads)
Labels file (labels.csv), one row per recording:
    file,subject,kind,onset_s,impact_s
    walk_01.csv,me,adl,,
    fall_forward_03.csv,me,fall,4.62,5.31         <- seconds from the start of THAT file
  * kind = adl | fall.  Falls: ONE fall per file (clip of about 8-15 s with the fall in the middle).
  * onset_s = moment the fall begins, impact_s = moment the body hits the ground (from a synchronized video, or use
    --auto_label to derive them from the acceleration peak; approximate - see sisfall_adapter.py).

Axis alignment (KFall frame, from the dataset's sensor figure): X = wearer's RIGHT, Y = UP, Z = BACKWARD (out of the
back).  --remap maps YOUR sensor axes to that frame (applied to both accelerometer and gyroscope), e.g. a board with
sensor X down, Y to the right, Z backward needs  --remap "sy,-sx,sz"  (model X = sensor y, model Y = - sensor x,
model Z = sensor z).  Only proper rotations are accepted (determinant +1).
KFall's LPMS sensor reports accelerometer values with the OPPOSITE sign of a normal MEMS accelerometer (gravity vector,
about -1 g on Y when upright), so accelerometer values are multiplied by --acc_sign (default -1).  Set --acc_sign 1 only
if your data already follows that convention.  After remapping, the quietest 2 s of each ADL recording is printed: it
should be close to (0, -0.93, 0).

Splits are made per RECORDING (falls) and in contiguous time blocks (long ADL recordings), never per window, so
overlapping windows cannot leak between train / validation / test.

Output (--out_dir): own_train.npz, own_val.npz, own_test.npz, own_summary.json
  own_train.npz -> use the tr_* arrays (training windows);  own_val.npz / own_test.npz -> te_* arrays (test-style windows).
"""
import argparse, json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_prep import windows_from_trials

FS = 100
COLS = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']


def parse_remap(spec):
    names = {'x': 0, 'y': 1, 'z': 2}; M = np.zeros((3, 3))
    parts = [p.strip().lower() for p in spec.split(',')]
    if len(parts) != 3: raise SystemExit('--remap needs three comma-separated entries, e.g. "sx,-sz,sy"')
    for i, p in enumerate(parts):
        m = re.fullmatch(r'([+-]?)s([xyz])', p)
        if not m: raise SystemExit(f'bad --remap entry "{p}" (use sx, -sx, sy, -sy, sz or -sz)')
        M[i, names[m.group(2)]] = -1.0 if m.group(1) == '-' else 1.0
    if abs(np.linalg.det(M) - 1.0) > 1e-9:
        raise SystemExit('--remap must be a proper rotation (determinant +1). A mirror image would flip the gyroscope '
                         'sign convention; change one more sign or swap two axes.')
    return M


def load_recording(path, fs, acc_unit, gyro_unit, M, acc_sign=-1):
    df = pd.read_csv(path); df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in COLS if c not in df.columns]
    if missing: raise SystemExit(f'{path}: missing columns {missing} (found {list(df.columns)})')
    x = df[COLS].to_numpy(np.float64)
    if acc_unit == 'ms2': x[:, :3] /= 9.80665
    if gyro_unit == 'rads': x[:, 3:] *= 180.0 / np.pi
    if fs != FS:                                             # resample to 100 Hz
        if fs % FS == 0:
            k = int(fs // FS); n = len(x) // k * k; x = x[:n].reshape(-1, k, 6).mean(axis=1)
        else:
            t_old = np.arange(len(x)) / fs; t_new = np.arange(0, t_old[-1], 1 / FS)
            x = np.stack([np.interp(t_new, t_old, x[:, c]) for c in range(6)], axis=1)
    x[:, :3] = acc_sign * (x[:, :3] @ M.T); x[:, 3:] = x[:, 3:] @ M.T      # remap both; KFall acc has the opposite sign
    return x.astype(np.float32)


def quiet_gravity(x, win=200):
    """Mean acceleration of the least-moving 2 s window (gyro energy)."""
    if len(x) < win: return x[:, :3].mean(0)
    g = np.linalg.norm(x[:, 3:], axis=1); c = np.convolve(g, np.ones(win) / win, 'valid'); i = int(np.argmin(c))
    return x[i:i + win, :3].mean(0)


def main(a):
    M = parse_remap(a.remap)
    lab = pd.read_csv(a.labels); lab.columns = [c.strip().lower() for c in lab.columns]
    need = {'file', 'subject', 'kind'}
    if not need <= set(lab.columns): raise SystemExit(f'labels file needs columns {sorted(need)} (+ onset_s, impact_s for falls)')
    subjects = {s: 200 + i + 1 for i, s in enumerate(sorted(lab['subject'].astype(str).unique()))}
    print('subject ids:', subjects)
    rng = np.random.default_rng(a.seed)

    falls, adls, report = [], [], []
    for _, r in lab.iterrows():
        path = os.path.join(a.recordings_dir, str(r['file']))
        x = load_recording(path, a.fs, a.acc_unit, a.gyro_unit, M, a.acc_sign); sid = subjects[str(r['subject'])]; kind = str(r['kind']).strip().lower()
        if kind == 'adl':
            g = quiet_gravity(x); report.append((r['file'], 'adl', len(x) / FS, g))
            adls.append(dict(file=r['file'], x=x, subj=sid))
        elif kind == 'fall':
            if a.auto_label or pd.isna(r.get('onset_s')) or pd.isna(r.get('impact_s')):
                from sisfall_adapter import label_fall
                lb = label_fall(x)
                if lb is None: print(f'  skipped {r["file"]}: no clear impact peak'); continue
                on, im = lb
            else:
                on, im = int(round(float(r['onset_s']) * FS)), int(round(float(r['impact_s']) * FS))
            if not (0 < on < im <= len(x)): raise SystemExit(f'{r["file"]}: bad onset/impact ({on}, {im}) for {len(x)} samples')
            falls.append(dict(file=r['file'], x=x, subj=sid, onset=on, impact=im)); report.append((r['file'], 'fall', (im - on) / FS, quiet_gravity(x)))
        else: raise SystemExit(f'{r["file"]}: kind must be adl or fall')

    bad = [(f, g) for f, k, _, g in report if k == 'adl' and (abs(g[0]) > .25 or abs(g[2]) > .25 or not (-1.25 < g[1] < -0.65))]
    print(f'\ngravity check (quietest 2 s of each ADL recording, expected about (0, -0.93, 0) g):')
    for f, k, d, g in report[:6]: print(f'  {f:28s} {k:4s} {np.round(g, 2)}')
    if bad: print(f'  WARNING: {len(bad)} ADL recording(s) are not aligned with the model frame, e.g. {bad[0][0]} {np.round(bad[0][1], 2)} -> fix --remap')

    # ---- splits: falls per recording (stratified), ADL recordings in contiguous time blocks
    nf = len(falls); order = list(rng.permutation(nf))
    n_val = max(1, int(round(a.val_frac * nf))) if nf >= 3 else 0; n_test = max(1, int(round(a.test_frac * nf))) if nf >= 3 else 0
    split = {'val': [falls[i] for i in order[:n_val]], 'test': [falls[i] for i in order[n_val:n_val + n_test]], 'train': [falls[i] for i in order[n_val + n_test:]]}
    chunk = int(a.adl_chunk_s * FS); gap = FS
    fr = {'train': (0.0, 1 - a.val_frac - a.test_frac), 'val': (1 - a.val_frac - a.test_frac, 1 - a.test_frac), 'test': (1 - a.test_frac, 1.0)}
    for rec in adls:
        x = rec['x']; T = len(x)
        for name, (lo, hi) in fr.items():
            s, e = int(lo * T) + (gap if lo > 0 else 0), int(hi * T) - (gap if hi < 1 else 0)
            for c0 in range(s, e - chunk + 1, chunk):
                split[name].append(dict(x=x[c0:c0 + chunk], subj=rec['subj'], fall=False))
    out = {}
    os.makedirs(a.out_dir, exist_ok=True)
    for name, items in split.items():
        trials = [(dict(x=i['x'], subj=i['subj'], fall=True, onset=i['onset'], impact=i['impact']) if 'onset' in i else dict(x=i['x'], subj=i['subj'], fall=False, onset=-1, impact=-1)) for i in items]
        if not trials: print(f'  split {name}: empty'); continue
        w = windows_from_trials(trials, a.seed); np.savez_compressed(os.path.join(a.out_dir, f'own_{name}.npz'), **w)
        key = 'tr' if name == 'train' else 'te'; y = w[f'{key}_y']
        out[name] = dict(recordings=len(items), falls=sum('onset' in i for i in items), windows=int(len(y)), adl_windows=int((y == 0).sum()), preimpact_windows=int((y == 1).sum()))
        print(f'  own_{name}.npz: {out[name]}')
    json.dump(out, open(os.path.join(a.out_dir, 'own_summary.json'), 'w'), indent=1)
    if out.get('val', {}).get('falls', 0) < 5 or out.get('test', {}).get('falls', 0) < 5:
        print('\nNOTE: fewer than 5 falls in validation or test - results on your own data will be very noisy. Record more falls.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--recordings_dir', required=True); p.add_argument('--labels', required=True); p.add_argument('--out_dir', default='own_windows')
    p.add_argument('--fs', type=float, default=100, help='sampling rate of your CSVs (Hz)')
    p.add_argument('--acc_unit', choices=('g', 'ms2'), default='g'); p.add_argument('--gyro_unit', choices=('dps', 'rads'), default='dps')
    p.add_argument('--remap', default='sx,sy,sz', help='how sensor axes map to the KFall frame (X right, Y up, Z backward), e.g. "sy,-sx,sz" (see top of file)')
    p.add_argument('--acc_sign', type=int, choices=(-1, 1), default=-1, help='-1: accelerometer sign convention of KFall (default); 1: leave as is')
    p.add_argument('--auto_label', action='store_true', help='derive fall onset/impact from the acceleration peak (approximate)')
    p.add_argument('--adl_chunk_s', type=float, default=10.0); p.add_argument('--val_frac', type=float, default=0.2); p.add_argument('--test_frac', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=0)
    main(p.parse_args())
