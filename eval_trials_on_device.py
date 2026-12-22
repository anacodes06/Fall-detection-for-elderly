#!/usr/bin/env python3
"""Run whole trials through the model on the ESP32 and write a results table like:

    Timestamp | Trial ID | Actual label | Predicted label | Fall score

The ESP32 runs eval_main.c (flash it first). This script cuts every trial into windows, sends them over Wi-Fi,
collects the fall score the chip returns, and writes <out>/deployed_model_results.csv plus a summary.

Two kinds of trials can be mixed in one run:
  --data      trials already in the frame the model was trained in (for example KFall): used as they are
  --own-data  trials recorded with YOUR IMU (logger.py): the axis remap and gyro bias are applied first
              (--remap 5 is the mapping in your firmware: gyro = RG * g, accelerometer = -(RG * a))
Each kind gets its own metrics block, so you can show the dataset result and the own-sensor result side by side.

Join the ESP32_FALL_DETECT Wi-Fi (password 12345678), then for example:
  python eval_trials_on_device.py --data kfall_test --labels kfall_test/labels.csv ^
         --own-data logs --remap 5 --bias_s 2.0

Trial files: CSVs named like S11T20R01.csv with the columns AccX AccY AccZ GyrX GyrY GyrZ (g and deg/s).
Labels files: CSV with the columns "Sensor File", "Fall_onset_frame", "Fall_Impact_frame" (logger.py writes
fall_labels.csv in this format; if a file has several rows, the last one is used). A trial that is not listed is an
ADL trial (all windows non_fall), except fall tasks T20-T34: those need marks and are skipped without them.
"""
import argparse
import csv
import re
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

MAGIC = 0x45564131
CHANNELS = ["AccX", "AccY", "AccZ", "GyrX", "GyrY", "GyrZ"]

# Axis mappings as (accelerometer matrix, gyro matrix). Cases 1-4 use the same rotation for both (the old REMAP_CASE).
# Case 5 is the mapping in your firmware:  out_gyro = RG * g   and   out_acc = -(RG * a)
RG = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float64)
_R = {
    1: [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    2: [[0, 0, -1], [1, 0, 0], [0, -1, 0]],
    3: [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    4: [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
}
REMAPS = {k: (np.array(v, dtype=np.float64), np.array(v, dtype=np.float64)) for k, v in _R.items()}
REMAPS[5] = (-RG, RG)


def recv_all(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("the ESP32 closed the connection")
        buf += chunk
    return bytes(buf)


def load_trial(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        idx = {h: i for i, h in enumerate(header)}
        missing = [c for c in CHANNELS if c not in idx]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}; header is {header}")
        rows = [r for r in rd if r]
    data = np.array([[float(r[idx[c]]) for c in CHANNELS] for r in rows], dtype=np.float64)
    if "FrameCounter" in idx:
        frames = np.array([int(float(r[idx["FrameCounter"]])) for r in rows])
    else:
        frames = np.arange(1, len(rows) + 1)
    return data, frames


def load_labels(path):
    """File name -> (onset, impact), or None if the last row for that file has no marks.
    A file can have several rows (every attempt appends one); the LAST row belongs to the recording that was kept."""
    labels, rows_per_file = {}, {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
            name, on, im = r.get("sensor file"), r.get("fall_onset_frame"), r.get("fall_impact_frame")
            if not name:
                continue
            rows_per_file[name] = rows_per_file.get(name, 0) + 1
            labels[name] = (int(float(on)), int(float(im))) if on and im else None
    repeated = sum(1 for n in rows_per_file.values() if n > 1)
    if repeated:
        print(f"  note: {repeated} files have several rows in {Path(path).name}; the last row of each is used")
    return labels


def first_detection(pred, ts_end, k):
    run = 0
    for j, v in enumerate(pred):
        run = run + 1 if v else 0
        if run >= k:
            return float(ts_end[j])
    return None


def block(title, ts, args):
    """Metrics text for a group of trials."""
    tp = fn = fp = tn = 0
    for t in ts:
        a, pr = t["actual"], t["pred"]
        tp += int(np.sum(pr & a)); fn += int(np.sum(~pr & a))
        fp += int(np.sum(pr & ~a)); tn += int(np.sum(~pr & ~a))
    n_all = tp + fn + fp + tn
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    acc = (tp + tn) / max(n_all, 1)
    fa_hr = fp / max(tn + fp, 1) * 3600.0 / args.stride_s
    s = [f"=== {title}: {len(ts)} trials, {n_all} windows ===",
         f"Confusion (windows): TP {tp}  FN {fn}  FP {fp}  TN {tn}",
         f"Accuracy {acc:.3f} | Sensitivity {sens:.3f} | Specificity {spec:.3f} | Precision {prec:.3f} | F1 {f1:.3f}",
         f"False-alarm windows per hour (before debounce): {fa_hr:.0f}", ""]
    falls = [t for t in ts if t["impact_t"] is not None]
    if falls:
        s.append(f"Fall trials (detection = {args.consec} consecutive fall window(s); lead = impact time - detection time):")
        leads = []
        for t in falls:
            mask = t["ts_end"] >= t["onset_t"]
            det = first_detection(t["pred"][mask], t["ts_end"][mask], args.consec)
            if det is None:
                s.append(f"  {t['tid']}: MISSED (no detection after the onset)")
            elif det <= t["impact_t"]:
                lead = (t["impact_t"] - det) * 1000
                leads.append(lead)
                s.append(f"  {t['tid']}: detected {lead:.0f} ms BEFORE impact")
            else:
                s.append(f"  {t['tid']}: detected {(det - t['impact_t']) * 1000:.0f} ms AFTER impact (late)")
        s.append(f"  detected before impact: {len(leads)} of {len(falls)}"
                 + (f" | lead time mean {np.mean(leads):.0f} ms, min {np.min(leads):.0f} ms, max {np.max(leads):.0f} ms" if leads else ""))
    adl = [t for t in ts if t["impact_t"] is None]
    if adl:
        fa = [t["tid"] for t in adl if first_detection(t["pred"], t["ts_end"], args.consec) is not None]
        s.append(f"ADL trials with a false alarm: {len(fa)} of {len(adl)}" + (f" ({', '.join(fa)})" if fa else ""))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="folder of trials already in the model's frame (e.g. KFall)")
    ap.add_argument("--labels", default=None, help="labels CSV for --data")
    ap.add_argument("--own-data", default=None, help="folder of trials recorded with your IMU (logger.py)")
    ap.add_argument("--own-labels", default=None, help="labels CSV for --own-data (default: <own-data>/fall_labels.csv)")
    ap.add_argument("--remap", type=int, choices=[1, 2, 3, 4, 5], default=None,
                    help="axis mapping for --own-data: 1-4 = the old REMAP_CASE, 5 = the RG mapping with negated "
                         "accelerometer that is in your firmware now")
    ap.add_argument("--bias_s", type=float, default=0.0,
                    help="--own-data: subtract the gyro mean of the first N seconds of each trial (trial must start still)")
    ap.add_argument("--host", default="192.168.4.1")
    ap.add_argument("--tcp-port", type=int, default=3334)
    ap.add_argument("--out", default="results")
    ap.add_argument("--rate_hz", type=float, default=100.0, help="sampling rate of the trial files")
    ap.add_argument("--stride_s", type=float, default=0.25, help="spacing between windows (table rows)")
    ap.add_argument("--post_impact_s", type=float, default=0.0,
                    help="windows ending up to this long after the impact still count as fall")
    ap.add_argument("--threshold", type=float, default=None, help="default: the threshold exported with the model")
    ap.add_argument("--consec", type=int, default=1, help="consecutive fall windows needed for a detection (lead time)")
    ap.add_argument("--ts", choices=["end", "start"], default="end", help="what the Timestamp column shows")
    ap.add_argument("--short-ids", action="store_true", help="Trial ID as T1, T2, ... instead of the file name")
    ap.add_argument("--plots", action="store_true", help="save a score-versus-time plot for every trial")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    if not args.data and not args.own_data:
        sys.exit("Give --data and/or --own-data")
    if args.own_data and args.remap is None:
        sys.exit("--own-data needs --remap N (5 = the RG mapping in your firmware; 1 to 4 = the old cases).")

    try:
        sock = socket.create_connection((args.host, args.tcp_port), timeout=10)
    except OSError as e:
        sys.exit(f"Could not connect: {e}\nIs the laptop on the ESP32_FALL_DETECT Wi-Fi, and is eval_main.c running?")
    sock.settimeout(30)
    magic, win, ch = struct.unpack("<III", recv_all(sock, 12))
    (thr_dev,) = struct.unpack("<f", recv_all(sock, 4))
    if magic != MAGIC or ch != 6:
        sys.exit("The board is not running eval_main.c with a 6-channel model")
    thr = args.threshold if args.threshold is not None else thr_dev
    rate = args.rate_hz
    stride = max(1, int(round(args.stride_s * rate)))
    post = int(round(args.post_impact_s * rate))
    print(f"Model window {win} samples ({win / rate:.2f} s), threshold {thr:.3f}, window every {stride} samples ({stride / rate:.2f} s)")

    trials, windows, used_ids = [], [], set()
    stand_g = []

    def collect(folder, label_file, own):
        files = sorted(Path(folder).glob("S*T*R*.csv"))
        labels = load_labels(label_file) if label_file and Path(label_file).exists() else {}
        kind = "own-IMU" if own else "dataset"
        print(f"{kind}: {len(files)} trial files in {folder}, {len(labels)} with fall labels")
        for path in files:
            data, frames = load_trial(path)
            if own:
                Ra, Rg = REMAPS[args.remap]
                data = np.hstack([data[:, :3] @ Ra.T, data[:, 3:] @ Rg.T])
                stand_g.append(data[: max(1, int(rate)), :3].mean(axis=0))      # first second, after the remap
                if args.bias_s > 0:
                    data[:, 3:] -= data[: max(1, int(args.bias_s * rate)), 3:].mean(axis=0)
            if len(data) < win:
                print(f"  skipping {path.name}: only {len(data)} samples")
                continue
            ends = np.arange(win - 1, len(data), stride)
            lab = labels.get(path.name)
            task = re.search(r"T(\d{2})R", path.stem)
            if lab is None and task and 20 <= int(task.group(1)) <= 34:
                why = "its last label row has no onset or impact" if path.name in labels else "it has no label row"
                print(f"  skipping {path.name}: a fall task but {why}")
                continue
            if lab:
                onset, impact = lab
                actual = (frames[ends] >= onset) & (frames[ends] <= impact + post)
                onset_t = float(np.searchsorted(frames, onset)) / rate
                impact_t = float(np.searchsorted(frames, impact)) / rate
            else:
                actual = np.zeros(len(ends), dtype=bool)
                onset_t = impact_t = None
            if args.short_ids:
                tid = f"T{len(trials) + 1}"
            else:
                tid = path.stem if path.stem not in used_ids else f"own_{path.stem}"
            used_ids.add(tid)
            trials.append(dict(tid=tid, own=own, ends=ends, actual=actual, onset_t=onset_t,
                               impact_t=impact_t, first=len(windows), n=len(ends)))
            windows.extend(data[e - win + 1: e + 1].astype("<f4") for e in ends)

    if args.data:
        collect(args.data, args.labels, own=False)
    if args.own_data:
        own_labels = args.own_labels or str(Path(args.own_data) / "fall_labels.csv")
        collect(args.own_data, own_labels, own=True)
    if not windows:
        sys.exit("No windows to send (no trial files found, or all are too short)")
    if stand_g:
        g = np.median(np.array(stand_g), axis=0)
        print(f"own-IMU check: median acceleration in the first second of each trial, after the remap = "
              f"({g[0]:+.2f}, {g[1]:+.2f}, {g[2]:+.2f}) g; the model expects about (0, -1, 0) when standing")
        if not g[1] < -0.7:
            print("WARNING: gravity is not on -Y after the remap, so the board orientation is not the one the remap cases assume."
                  " Do the trials start standing still? If you remounted the board, re-derive the remap.")
        print("(This checks the gravity axis only. It cannot tell the four remap cases apart: use remap_check.py for that.)")

    W = np.stack(windows)
    p = np.full(len(W), np.nan)
    us = np.zeros(len(W))
    print(f"Sending {len(W)} windows to the chip...")
    t0 = time.time()
    try:
        for start in range(0, len(W), args.batch):
            idx = range(start, min(start + args.batch, len(W)))
            sock.sendall(b"".join(struct.pack("<I", i) + W[i].tobytes() for i in idx))
            for _ in idx:
                i, pr, t_us = struct.unpack("<IfI", recv_all(sock, 12))
                p[i], us[i] = pr, t_us
    finally:
        sock.close()
    print(f"Done in {time.time() - t0:.1f} s. Inference on the chip: mean {us.mean():.0f} us, max {us.max():.0f} us")
    if np.isnan(p).any():
        sys.exit("Some windows got no reply, run again")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = out / "deployed_model_results.csv"
    with open(table, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Timestamp", "Trial ID", "Actual label", "Predicted label", "Fall score"])
        for t in trials:
            pt = p[t["first"]: t["first"] + t["n"]]
            t["p"], t["pred"] = pt, pt >= thr
            t["ts_end"] = t["ends"] / rate
            ts = t["ts_end"] if args.ts == "end" else (t["ends"] - win + 1) / rate
            t["ts_show"] = ts
            for j in range(t["n"]):
                w.writerow([f"{ts[j]:.2f}", t["tid"], "fall" if t["actual"][j] else "non_fall",
                            "fall" if t["pred"][j] else "non_fall", f"{pt[j]:.2f}"])

    lines = [f"Deployed model evaluated on the ESP32-S3 | threshold {thr:.3f} | window {win / rate:.2f} s, stride {args.stride_s:.2f} s", ""]
    ds = [t for t in trials if not t["own"]]
    own = [t for t in trials if t["own"]]
    if ds and own:
        lines += block("ALL TRIALS", trials, args) + [""]
    if ds:
        lines += block("DATASET TRIALS" if own else "ALL TRIALS", ds, args) + [""]
    if own:
        lines += block(f"OWN-IMU TRIALS (remap case {args.remap})" if ds else f"ALL TRIALS (own IMU, remap case {args.remap})", own, args) + [""]
    text = "\n".join(lines).rstrip()
    print("\n" + text)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")

    print("\nFirst rows of the table:")
    print(f"{'Timestamp':<10}{'Trial ID':<14}{'Actual label':<14}{'Predicted label':<17}{'Fall score':>10}")
    t = trials[0]
    for j in range(min(6, t["n"])):
        print(f"{t['ts_show'][j]:<10.2f}{t['tid']:<14}{'fall' if t['actual'][j] else 'non_fall':<14}"
              f"{'fall' if t['pred'][j] else 'non_fall':<17}{t['p'][j]:>10.2f}")
    print(f"\nSaved: {table}\n       {out / 'summary.txt'}")

    if args.plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("(install matplotlib for --plots)")
            return
        for t in trials:
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.plot(t["ts_end"], t["p"], marker="o", ms=3, label="fall score")
            ax.axhline(thr, color="gray", ls="--", label=f"threshold {thr:.2f}")
            if t["impact_t"] is not None:
                ax.axvspan(t["onset_t"], t["impact_t"], color="red", alpha=0.15, label="onset to impact")
            ax.set_ylim(0, 1.02); ax.set_xlabel("time (s)"); ax.set_ylabel("fall score"); ax.set_title(t["tid"])
            ax.legend(loc="upper left", fontsize=7)
            fig.tight_layout(); fig.savefig(out / f"{t['tid']}.png", dpi=120); plt.close(fig)
        print(f"Plots saved in {out}")


if __name__ == "__main__":
    main()