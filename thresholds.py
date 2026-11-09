"""Decision-threshold selection + event-level metrics at an arbitrary threshold (numpy only).

Windows are scored with p = P(fall). A window is flagged when p >= t.
Threshold rule (chosen on VALIDATION subjects only): the lowest t whose false-alarm rate on ADL windows
is <= max_fpr, i.e. the highest event recall that fits the false-alarm budget."""
import numpy as np

FS = 100


def pick_threshold(p, d, max_fpr=0.01):
    pa = np.sort(p[d['y'] == 0])[::-1]                      # ADL scores, descending
    k = int(np.floor(max_fpr * len(pa)))                    # number of ADL windows allowed to fire
    if k >= len(pa):
        return 0.0
    higher = pa[:k][pa[:k] > pa[k]]                         # scores strictly above the (k+1)-th largest
    return float((pa[k] + (higher.min() if len(higher) else 1.0)) / 2)   # midpoint -> less brittle than the edge


def event_metrics(p, d, t):
    """Paper definitions: one TP/FN per fall instance (>=1 pre-impact window flagged), every ADL window its own TN/FP.
    Lead time = (impact frame - end of first flagged window) * 10 ms."""
    y, flag = d['y'], p >= t
    adl = y == 0
    TN, FP = int((~flag[adl]).sum()), int(flag[adl].sum())
    TP = FN = 0; leads = []
    for i in np.unique(d['inst'][y == 1]):
        m = (d['inst'] == i) & (y == 1)
        o = np.argsort(d['end'][m]); f, e = flag[m][o], d['end'][m][o]
        if f.any():
            TP += 1; leads.append(max(0, d['impact'][m][0] - e[f.argmax()]) * 1000.0 / FS)
        else:
            FN += 1
    dv = lambda a, b: a / b if b else 0.0
    prec, rec = dv(TP, TP + FP), dv(TP, TP + FN)
    L = np.array(leads) if leads else np.array([np.nan])
    return dict(thr=float(t), acc=dv(TP + TN, TP + TN + FP + FN), prec=prec, rec=rec, spec=dv(TN, TN + FP),
                f1=dv(2 * prec * rec, prec + rec), TP=TP, FN=FN, FP=FP, TN=TN, lead_mean=float(np.nanmean(L)),
                lead_std=float(np.nanstd(L)), lead_ge_333=int((L >= 333).sum()), n_falls=TP + FN)


def fmt(r):
    return (f"thr {r['thr']:.4f} | Rec {r['rec']*100:.1f} | Prec {r['prec']*100:.1f} | Spec {r['spec']*100:.2f} | "
            f"F1 {r['f1']*100:.1f} | missed {r['FN']}/{r['n_falls']} | false alarms {r['FP']} | "
            f"lead {r['lead_mean']:.0f}±{r['lead_std']:.0f} ms | lead>=333ms: {r['lead_ge_333']}/{r['n_falls']}")
