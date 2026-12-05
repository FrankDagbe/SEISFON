"""Evaluation with the version-1 score (R2 per period in ln(SA + 1e-4 g), per step, averaged): Train / Val / Test,
per time step, per country and per magnitude bin. Works for SEISFON-RT and for any benchmark callable batch -> Tr."""
import numpy as np, pandas as pd
from .core import predict_ln, r2, NT, BINS, LAB

EVERY = {"Train": 20, "Val": 2, "Test": 2}


def _group_r2(p, y, sel):
    return r2(p[sel], y[sel]).mean() if sel.sum() > 5 else np.nan


def evaluate(D, model, out_dir=None, name="seisfon_rt", every=EVERY):
    """Returns (summary: split x group, mean over the 21 steps; by_step: one row per split and step). Writes CSVs if out_dir."""
    rows = []
    for sp in ("Train", "Val", "Test"):
        res = predict_ln(D, model, sp, every[sp])
        for t in range(NT):
            p, y, e = res[t]
            r = {"all": r2(p, y).mean()}
            for c in ("Chile", "Japan"): r[c] = _group_r2(p, y, D.country[e] == c)
            for b in BINS: r[b] = _group_r2(p, y, D.bin[e] == b)
            rows.append(dict(split=sp, step=LAB[t], **{k: float(v) for k, v in r.items()}))
    by_step = pd.DataFrame(rows)
    summary = by_step.drop(columns="step").groupby("split", sort=False).mean().loc[["Train", "Val", "Test"]].round(3)
    if out_dir is not None:
        by_step.to_csv(out_dir / f"{name}_r2_by_step.csv", index=False); summary.to_csv(out_dir / f"{name}_r2_summary.csv")
    return summary, by_step


def windows(by_step):
    """Mean R2 per time window, per split."""
    W = {"3-9 s": range(0, 3), "12-30 s": range(3, 10), "33-60 s": range(10, 20), "EoS": range(20, 21)}
    out = {sp: {w: by_step[by_step.split == sp]["all"].to_numpy()[list(ts)].mean() for w, ts in W.items()} for sp in ("Train", "Val", "Test")}
    return pd.DataFrame(out).T.round(3)
