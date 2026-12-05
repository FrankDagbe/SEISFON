"""Step 3c: final stations per earthquake with the ORIGINAL Method B (selection/kmedoids.py + utils/weighting.py):
the anchor (nearest station) is always kept; the other 19 = one per k-medoids cluster, drawn with p ~ weight_distance x weight_pga."""
import sys, numpy as np, pandas as pd
from .orig.selection.kmedoids import kmedoids_pam
from .orig.utils.weighting import weight_distance, weight_pga
from . import paths as P_


def main():
    # Step 3 again, with the ORIGINAL Method B code (selection/kmedoids.py + utils/weighting.py), plus one agreed change:
    # the station nearest the epicentre (anchor) is always kept; the other 19 come from Method B on the remaining stations.
    K = 20
    P = pd.read_csv(P_.f("sel3b"), dtype={"evid": str, "sid": str})   # same records, events, splits; re-select stations
    norms = dict(distance_max=P.repi.max(), pga_max=P.pga.max(), vs30_min=P.vs30.min(), vs30_max=P.vs30.max())   # catalogue-wide, as compute_global_normalization
    rng = np.random.default_rng(42)                               # as select_representatives_kmedoids_importance(random_state=42)
    P["selected"] = False; P["anchor"] = False
    for (c, e), g in P.groupby(["country", "evid"], sort=True):
        a = g.repi.idxmin(); P.loc[a, ["selected", "anchor"]] = True
        if len(g) <= K: P.loc[g.index, "selected"] = True; continue
        r = g.drop(index=a)
        feats = np.column_stack([r.az / (2 * np.pi), r.repi / norms["distance_max"],
                                 (r.vs30 - norms["vs30_min"]) / (norms["vs30_max"] - norms["vs30_min"]), r.pga / norms["pga_max"]])
        w_imp = weight_distance(r.repi.values) * weight_pga(r.pga.values)
        med = kmedoids_pam(feats, k=K - 1)                         # original PAM (random start, seed 42)
        lab = np.argmin(np.linalg.norm(feats[:, None, :] - feats[med][None, :, :], axis=2), axis=1)
        for k in range(K - 1):
            m = np.where(lab == k)[0]
            if len(m) == 0: continue
            p = w_imp[m]; p = p / p.sum() if p.sum() > 0 else None
            P.loc[r.index[rng.choice(m, p=p)], "selected"] = True
    P.to_csv(P_.f("sel3c"), index=False)
    F = P[P.selected & P.event_kept]
    old = pd.read_csv(P_.f("sel3b"), dtype={"evid": str, "sid": str}); old = old[old.selected & old.event_kept]
    for c in ("Japan", "Chile"):
        f = F[F.country == c]; o = old[old.country == c]; g = f.groupby("evid").size()
        same = len(set(zip(f.evid, f.sid)) & set(zip(o.evid, o.sid))) / len(f)
        print(f"{c}: {f.evid.nunique()} eqs | {len(f)} records | stations per eq {g.min()}-{g.max()} | {f.sid.nunique()} stations | same as the softmax version: {same:.0%}")
