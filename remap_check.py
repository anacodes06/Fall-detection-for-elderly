#!/usr/bin/env python3
"""Pick the REMAP_CASE for your IMU from dataset trials of a forward bend or pick-up.

Use trials that are already in the frame the model was trained in (for example KFall task T03, pick up an object,
or T02, bend the back). The trial should start with the person standing still.

  python remap_check.py kfall_test/SA06T03R01.csv kfall_test/SA07T03R01.csv

What it does: finds which axis carries gravity while standing, then which axis gains gravity at the deepest part of
the bend. That is the forward-bend direction in the model's frame, which selects the case:
  gains +X -> 1    gains -X -> 2    gains +Z -> 3    gains -Z -> 4
The cases assume the model's gravity axis is Y reading about -1 g, and that your own recordings have gravity on X
reading about -1 g with a forward bend moving gravity toward +Z (as in session_20261117_070722.csv).
"""
import argparse
import csv
from collections import Counter

import numpy as np

ACC = ["AccX", "AccY", "AccZ"]
NAMES = "XYZ"
CASE = {(0, 1): 1, (0, -1): 2, (2, 1): 3, (2, -1): 4}


def load_acc(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        idx = {h: i for i, h in enumerate(header)}
        rows = [r for r in rd if r]
    return np.array([[float(r[idx[c]]) for c in ACC] for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trials", nargs="+")
    ap.add_argument("--stand_s", type=float, default=1.0, help="seconds at the start used as standing")
    ap.add_argument("--rate_hz", type=float, default=100.0)
    args = ap.parse_args()

    votes = []
    for path in args.trials:
        a = load_acc(path)
        k = np.ones(5) / 5
        a = np.vstack([np.convolve(a[:, i], k, mode="same") for i in range(3)]).T
        stand = a[: max(5, int(args.stand_s * args.rate_hz))].mean(axis=0)
        g = int(np.argmax(np.abs(stand)))
        gsign = int(np.sign(stand[g]))
        print(f"{path}: standing mean {np.round(stand, 2)} -> gravity on {NAMES[g]} ({'+' if gsign > 0 else '-'})")
        if g != 1 or gsign > 0:
            print("  WARNING: the model's frame has gravity on Y reading about -1 g; this trial does not look like that,"
                  " so check that the file is in the model's frame and starts standing")
        order = np.argsort(np.abs(a[:, g]))[:50]
        bend = a[order].mean(axis=0)
        other = [i for i in range(3) if i != g]
        ax = max(other, key=lambda i: abs(bend[i]))
        sign = int(np.sign(bend[ax]))
        print(f"  deepest bend: mean acc {np.round(bend, 2)} -> gravity moves toward {'+' if sign > 0 else '-'}{NAMES[ax]}")
        if ax == 1:
            print("  (moves toward the gravity axis itself, so this trial has no clear bend; skipped)")
            continue
        votes.append(CASE[(ax, sign)])

    if not votes:
        print("\nNo usable trial. Use a clear forward bend or pick-up that starts standing.")
        return
    case, n = Counter(votes).most_common(1)[0]
    print(f"\nVotes per case: {dict(Counter(votes))}")
    print(f"Recommended REMAP_CASE = {case} ({n} of {len(votes)} trials agree)")
    if n < len(votes):
        print("The trials disagree: check them, because bends sideways or with a turn point somewhere else.")
    print(f"Use it as:  --remap {case}  in eval_trials_on_device.py, and  #define REMAP_CASE {case}  in fall_main.c")


if __name__ == "__main__":
    main()
