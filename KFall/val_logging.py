"""
Per-5-epoch validation logging for the KFall pre-impact detector.

Metric definitions below reproduce your logs exactly (checked on fold 0/1 teachers):
  * a fall trial = unique (subject, instance) with impact >= 0
  * a trial is DETECTED if any y==1 window in it is predicted positive
  * lead time = (impact - end of FIRST predicted y==1 window) * ms_per_sample
  * Rec  = detected trials / fall trials              (event level)
  * FA   = predicted-positive windows with y == 0     (window level)
  * Spec = 1 - FA / (number of y == 0 windows)        (window level)
  * Prec = detected trials / (detected trials + FA)   (hybrid, as in your logs)
  * Acc  = (TN windows + detected trials) / (neg windows + fall trials)
"""
import numpy as np


# ----------------------------------------------------------------- metrics
def event_metrics(prob, y, subj, inst, end, impact, thr, ms_per_sample=10.0, min_lead_ms=333.0):
    prob, y = np.asarray(prob), np.asarray(y)
    pred = prob > thr
    neg = y == 0
    fa, n_neg = int((pred & neg).sum()), int(neg.sum())

    key = np.asarray(subj, np.int64) * 1_000_000 + np.asarray(inst, np.int64)
    n_events = len(np.unique(key[np.asarray(impact) >= 0]))

    hit = pred & (y == 1)
    hk, he, hi = key[hit], np.asarray(end)[hit], np.asarray(impact)[hit]
    order = np.lexsort((he, hk))                      # sort by trial, then window end
    hk, he, hi = hk[order], he[order], hi[order]
    uk, first = np.unique(hk, return_index=True)      # first positive window per trial
    lead = (hi[first] - he[first]) * ms_per_sample
    tp = len(uk)

    prec = tp / max(tp + fa, 1)
    rec = tp / max(n_events, 1)
    return dict(
        thr=float(thr), rec=100 * rec, prec=100 * prec, spec=100 * (1 - fa / n_neg),
        f1=100 * 2 * prec * rec / max(prec + rec, 1e-9),
        acc=100 * ((n_neg - fa) + tp) / (n_neg + n_events),
        missed=n_events - tp, n_events=n_events, fa=fa,
        lead=float(lead.mean()) if tp else float("nan"),
        lead_sd=float(lead.std()) if tp else float("nan"),
        lead_ok=int((lead >= min_lead_ms).sum()),
    )


def pick_threshold(prob, y, max_fa_rate=0.01):
    """Smallest threshold with FA/neg <= max_fa_rate on the y==0 windows
    (same constraint as your 'chosen on validation' line). Lands within ~0.001 of
    your logged thresholds (e.g. 0.7085 vs 0.7089); validation counts are identical,
    test false alarms can differ by 1-2. Keep your own threshold code for final numbers."""
    neg_p = np.sort(np.asarray(prob)[np.asarray(y) == 0])[::-1]      # descending
    k = int(np.floor(max_fa_rate * len(neg_p)))
    return float(neg_p[k])            # windows with prob > thr: at most k of them


def format_line(tag, m):
    return (f"{tag} thr {m['thr']:.4f} | Rec {m['rec']:.1f} | Prec {m['prec']:.1f} | "
            f"Spec {m['spec']:.2f} | F1 {m['f1']:.1f} | missed {m['missed']}/{m['n_events']} | "
            f"false alarms {m['fa']} | lead {m['lead']:.0f}±{m['lead_sd']:.0f} ms | "
            f"lead>={333}ms: {m['lead_ok']}/{m['n_events']}")


# ------------------------------------------------- PyTorch glue (untested here)
def predict_prob(model, X, device, bs=2048):
    """P(class 1) for every window. X: float32 array (N, 50, 6), same preprocessing as training."""
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).to(device)
            out.append(torch.softmax(model(xb), dim=1)[:, 1].float().cpu().numpy())
    model.train()
    return np.concatenate(out)


def load_val_set(npz_path, val_subjects):
    d = np.load(npz_path)
    s = np.isin(d["te_subj"], val_subjects)           # validation = te_ windows of the validation subjects
    return {k: d["te_" + k][s] for k in ("X", "y", "subj", "inst", "end", "impact")}


def log_validation(model, val, device, epoch, logfile=None, max_fa_rate=0.01):
    """Call every 5 epochs. Logs validation at thr=0.5 and at the validation-chosen thr."""
    p = predict_prob(model, val["X"], device)
    args = (val["y"], val["subj"], val["inst"], val["end"], val["impact"])
    thr = pick_threshold(p, val["y"], max_fa_rate)
    lines = [f"ep {epoch:3d} | " + format_line("VAL @ 0.5   :", event_metrics(p, *args, 0.5)),
             f"ep {epoch:3d} | " + format_line("VAL @ chosen:", event_metrics(p, *args, thr))]
    for ln in lines:
        print(ln)
        if logfile:
            with open(logfile, "a") as f:
                f.write(ln + "\n")


# ------------------------------------------------------------ usage (in your loop)
# val = load_val_set("kfall_windows1.npz", fold_roles["student"])   # fold-0: the 16 student subjects
# for ep in range(1, EPOCHS + 1):
#     ...train one epoch...
#     if ep % 5 == 0:
#         log_validation(model, val, device, ep, logfile=f"val_fold{k}.log")
#         torch.save(model.state_dict(), f"ckpt_fold{k}_ep{ep}.pt")   # optional: lets curves be rebuilt offline