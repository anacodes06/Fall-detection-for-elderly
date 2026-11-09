"""Synthetic KFall-shaped tree for smoke-testing the pipeline (NOT real data).
Mimics: young  <root>/SA01/SA01T20R01_lpms1.csv (+ a duplicate _lpms2), labels <root>/label_data/SA01_label.xlsx
        elder  <root>/SE11/S11T01R01_lpms1.csv"""
import numpy as np, pandas as pd, os, sys
root = sys.argv[1]; rng = np.random.default_rng(0)
cols = ['TimeStamp(s)','FrameCounter','AccX(g)','AccY(g)','AccZ(g)','GyroX(deg/s)','GyroY(deg/s)','GyroZ(deg/s)','EulerX(deg)','EulerY(deg)','EulerZ(deg)']
def write(path, T, fall=None):
    fc = np.arange(1, T + 1); x = rng.normal(0, 1, (T, 9)).astype(np.float32)
    if fall: x[fall[0]:fall[1], :3] += np.linspace(0, 4, fall[1] - fall[0])[:, None]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(np.c_[fc / 100, fc, x], columns=cols).to_csv(path, index=False)
for s in range(1, 11):
    rows = []
    for task in list(range(1, 4)) + list(range(20, 23)):
        for trial in (1, 2):
            T = int(rng.integers(300, 500)); fall = None
            if task >= 20:
                on = int(rng.integers(120, 200)); im = on + int(rng.integers(50, 80)); fall = (on, im)
                rows.append((f'F01 ({task})' if trial == 1 else None, 'desc', trial, on + 1, im + 1))
            write(f'{root}/SA{s:02d}/SA{s:02d}T{task:02d}R{trial:02d}_lpms1.csv', T, fall)
    write(f'{root}/SA{s:02d}/SA{s:02d}T01R01_lpms2.csv', 300)                      # duplicate sensor file
    os.makedirs(f'{root}/label_data', exist_ok=True)
    pd.DataFrame(rows, columns=['Task Code (Task ID)','Description','Trial ID','Fall_onset_frame','Fall_impact_frame']).to_excel(f'{root}/label_data/SA{s:02d}_label.xlsx', index=False)
for s in range(11, 14):                                                             # elderly: ADL only
    for task in (1, 2, 3, 20):                                                      # task 20 = unlabeled fall-range -> must be skipped
        for trial in (1, 2):
            write(f'{root}/SE{s:02d}/S{s:02d}T{task:02d}R{trial:02d}_lpms1.csv', int(rng.integers(300, 500)))
print('fake kfall written')
