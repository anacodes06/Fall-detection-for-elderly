"""Step 1 (SisFall version) - build windowed data for the PreFallKD pipeline from SisFall.

Folder layout expected (the original SisFall release):
    <sisfall_root>/SA01/D01_SA01_R01.txt ... SE15/...     (+ Readme.txt)
Each file: 9 columns, 200 Hz, rows end with ';'
    ADXL345 acc xyz | ITG3200 gyro xyz | MMA8451Q acc xyz       (raw ADC counts)

What this adapter does
  1. converts counts to physical units with the dataset Readme formulas
        acc [g]      = (2*Range / 2^Resolution) * AD        ADXL345: +-16 g, 13 bit
        gyro [deg/s] = (2*Range / 2^Resolution) * RD        ITG3200: +-2000 deg/s, 16 bit
  2. keeps 6 channels: ADXL345 acc (g) + ITG3200 gyro (deg/s). The MMA8451Q (+-8 g) is dropped because it
     is redundant and saturates at impact. SisFall has NO magnetometer and NO Euler angles.
  3. resamples 200 Hz -> 100 Hz (mean of sample pairs) so 50-frame windows are still 0.5 s, as in the paper.
  4. SisFall has NO fall-onset / impact labels. They are DERIVED here (see label_fall below) - they are
     heuristic, not video-based like KFall's, so lead times are NOT comparable with the paper.

Subject ids: SAnn -> nn, SEnn -> 100+nn (so SA and SE never collide).
Output: same .npz schema as data_prep.py (tr_* / te_* arrays) -> train_teacher.py / train_student.py unchanged.
"""
import argparse, glob, os, re
import numpy as np
from data_prep import windows_from_trials, report

K_ACC = 2 * 16 / 2 ** 13          # ADXL345  g / LSB
K_GYR = 2 * 2000 / 2 ** 16        # ITG3200  deg/s / LSB
NAME = re.compile(r'([DF]\d{2})_(S[AE])(\d{2})_R(\d{2})', re.I)
FS_OUT = 100


def load_trial(path):
    """-> (T,6) float32 @ 100 Hz [accX accY accZ (g), gyrX gyrY gyrZ (deg/s)], plus the 200 Hz acc magnitude."""
    with open(path, 'r', errors='ignore') as f:
        txt = f.read().replace(';', ' ').replace(',', ' ')
    raw = np.array(txt.split(), dtype=np.float64)
    raw = raw[: len(raw) // 9 * 9].reshape(-1, 9)
    x = np.concatenate([raw[:, 0:3] * K_ACC, raw[:, 3:6] * K_GYR], axis=1)       # 200 Hz
    n = len(x) // 2 * 2
    x100 = x[:n].reshape(-1, 2, 6).mean(axis=1)                                  # 100 Hz
    return x100.astype(np.float32)


def label_fall(x, fs=FS_OUT, min_peak_g=2.0, quiet=0.10, smooth_s=0.10, max_dur_s=0.8, min_dur_s=0.2):
    """Heuristic onset/impact (row indices @100 Hz). Returns (onset, impact) or None if no clear impact.

    impact : sample of the maximum acceleration magnitude (SVM). Rejected if the peak < min_peak_g.
    onset  : last 'quiet' sample before the impact (smoothed | SVM - 1 g | <= quiet), searched only within
             [impact - max_dur_s, impact - min_dur_s]. If there is no quiet sample (e.g. falls while walking
             or jogging) onset = impact - max_dur_s. 0.8 s follows the paper's 'falls last < 800 ms'.
    """
    svm = np.linalg.norm(x[:, :3], axis=1)
    ip = int(np.argmax(svm))
    if svm[ip] < min_peak_g:
        return None
    k = max(1, int(smooth_s * fs))
    dev = np.convolve(np.abs(svm - 1.0), np.ones(k) / k, mode='same')
    lo, hi = max(0, ip - int(max_dur_s * fs)), ip - int(min_dur_s * fs)
    if hi <= lo:
        return None
    q = np.flatnonzero(dev[lo:hi + 1] <= quiet)
    onset = lo + int(q[-1]) if len(q) else lo
    return onset, ip


def sisfall_trials(a, stats):
    files = sorted(glob.glob(os.path.join(a.sisfall_root, 'S[AE]*', '*.txt')))
    assert files, f'no SisFall files found under {a.sisfall_root} (expected SA01/..., SE01/...)'
    for f in files:
        m = NAME.search(os.path.basename(f))
        if not m:
            continue
        code, grp, sid, _ = m.groups()
        subj = int(sid) + (100 if grp.upper() == 'SE' else 0)
        if grp.upper() == 'SE' and not a.include_elderly:
            continue
        x = load_trial(f)
        if code.upper().startswith('D'):
            stats['adl'] += 1
            yield dict(x=x, subj=subj, fall=False, onset=-1, impact=-1)
            continue
        lab = label_fall(x, max_dur_s=a.max_fall_s)
        if lab is None:
            stats['dropped'] += 1; continue
        stats['fall'] += 1; stats['dur'].append((lab[1] - lab[0]) / FS_OUT)
        stats['capped'] += int((lab[1] - lab[0]) / FS_OUT >= a.max_fall_s - 1e-6)
        yield dict(x=x, subj=subj, fall=True, onset=lab[0], impact=lab[1])


def plot_examples(a, n=12):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    files = sorted(glob.glob(os.path.join(a.sisfall_root, 'SA*', 'F*.txt')))[::max(1, 1700 // n)][:n]
    fig, axs = plt.subplots(3, 4, figsize=(16, 8))
    for f, ax in zip(files, axs.ravel()):
        x = load_trial(f); lab = label_fall(x, max_dur_s=a.max_fall_s)
        svm = np.linalg.norm(x[:, :3], axis=1); t = np.arange(len(x)) / FS_OUT
        ax.plot(t, svm, lw=.8); ax.set_title(os.path.basename(f)[:-4], fontsize=8)
        if lab:
            ax.axvline(lab[0] / FS_OUT, color='g'); ax.axvline(lab[1] / FS_OUT, color='r')
            ax.set_xlim(max(0, lab[1] / FS_OUT - 3), lab[1] / FS_OUT + 1)
    fig.suptitle('green = derived onset, red = derived impact (SVM in g)'); fig.tight_layout()
    fig.savefig(a.plot, dpi=110); print('saved', a.plot)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sisfall_root', required=True, help='folder containing SA01..SA23, SE01..SE15')
    p.add_argument('--out', default='sisfall_windows.npz')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no_elderly', dest='include_elderly', action='store_false',
                   help='use young adults only (elderly did ADLs only, except SE06)')
    p.add_argument('--max_fall_s', type=float, default=0.8, help='max derived fall duration (s)')
    p.add_argument('--plot', default=None, help='save a PNG of derived onset/impact for ~12 trials, then exit')
    a = p.parse_args()
    if a.plot:
        plot_examples(a)
    else:
        stats = dict(adl=0, fall=0, dropped=0, capped=0, dur=[])
        out = windows_from_trials(sisfall_trials(a, stats), a.seed)
        np.savez_compressed(a.out, **out)
        d = np.array(stats['dur'])
        print(f"ADL trials {stats['adl']} | fall trials {stats['fall']} (dropped, weak impact: {stats['dropped']}, "
              f"onset hit the {a.max_fall_s}s cap: {stats['capped']})")
        print('derived fall duration s  p10/p50/p90:', np.round(np.percentile(d, [10, 50, 90]), 3))
        report(out)
