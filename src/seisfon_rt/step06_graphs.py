"""Step 6: one graph per earthquake, with NO source information - everything is measured from the anchor
(the first station to record = node 0, never masked).
  node (fixed):  [cos phi, sin phi, log Vs30]          phi = direction from the anchor (anchor itself: 0, 0)
  Y (n, 21, 86): Tr(cumulative spectrum) at clock 3, 6, ..., 60 s and end of shaking;  Tr(x) = e x^(1/e) / 2
  edge i -> j:   [exp(-d_ij / l), 1/(|dVs30| + 1), cos(phi_j - phi_i), sin(phi_j - phi_i), r_j - r_i]
                 d = station-to-station km, l = median of d over Train earthquakes, r = km from the anchor (signed difference);
                 direction terms are 0 on edges touching the anchor
  masks:         this earthquake's hidden-station sets (from step 5)
The epicentre, magnitude etc. sit under 'info' for analysis only; the model never reads them."""
import pickle, numpy as np, pandas as pd
from . import paths as P_

Tr = lambda x: np.e * np.power(np.maximum(x, 0.0), 1 / np.e) / 2


def hav(la1, lo1, la2, lo2):
    p1, p2 = np.radians(la1), np.radians(la2); a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo2 - lo1) / 2) ** 2
    return 12742.0 * np.arcsin(np.sqrt(a))


def main():
    S = pd.read_csv(P_.f("sel3c"), dtype={"evid": str, "sid": str}); S = S[S.selected & S.event_kept]
    EV = pd.read_csv(P_.f("split"), dtype={"evid": str}).set_index("evid")
    M = pd.read_csv(P_.f("masks"), dtype={"masked_station_nums": str})
    SPEC = {}
    for k in ("spec_jp", "spec_cl"):
        for r in pickle.load(open(P_.f(k), "rb")): SPEC[r["eq"]] = r
    ev = {e: pd.concat([g[g.anchor], g[~g.anchor]]).reset_index(drop=True) for e, g in S.groupby("evid")}       # anchor = node 0
    # length scale l = median station-to-station distance over Train earthquakes
    D = {e: hav(g.slat.values[:, None], g.slon.values[:, None], g.slat.values[None], g.slon.values[None]) for e, g in ev.items()}
    L = float(np.median(np.concatenate([d[~np.eye(len(d), dtype=bool)] for e, d in D.items() if EV.loc[e, "split"] == "Train"])))
    G = {}
    for e, g in ev.items():
        sp = SPEC[e]; row = {s: i for i, s in enumerate(sp["ids"])}; n = len(g); d = D[e]
        Y = Tr(np.stack([np.nan_to_num(sp["Y"][row[s]]) for s in g.sid])).astype(np.float32)
        la, lo = g.slat.values.astype(float), g.slon.values.astype(float)
        x = (lo - lo[0]) * 111.0 * np.cos(np.radians(la[0])); y = (la - la[0]) * 111.0
        phi = np.arctan2(y, x); hd = np.arange(n) > 0; r = d[0]; vs = g.vs30.values.astype(float)
        geom = np.c_[np.cos(phi) * hd, np.sin(phi) * hd, np.log(vs + 1e-6)].astype(np.float32)
        src, dst = np.where(~np.eye(n, dtype=bool)); both = hd[src] & hd[dst]; dphi = phi[dst] - phi[src]
        ea = np.c_[np.exp(-d[src, dst] / L), 1.0 / (np.abs(vs[src] - vs[dst]) + 1.0), np.cos(dphi) * both, np.sin(dphi) * both, r[dst] - r[src]].astype(np.float32)
        mk = M[M.event_id == int(e)]; assert (mk.split == EV.loc[e, "split"]).all()
        G[int(e)] = dict(stations=g.sid.tolist(), station_codes=g.code.tolist(), anchor_index=0, anchor_station=g.sid.iloc[0],
                         geom=geom, Y=Y, edge_index=np.vstack([src, dst]).astype(np.int64), edge_attr=ea,
                         masks=[s.split(",") for s in mk.masked_station_nums], split=EV.loc[e, "split"], bin=EV.loc[e, "bin"], country=EV.loc[e, "country"],
                         info=dict(magnitude=float(EV.loc[e, "M"]), lat=la, lon=lo, vs30=vs, vs30_imputed=g.vs30_imputed.values.astype(bool),
                                   r_from_anchor_km=r, length_scale_km=L, periods=sp["sheets"], times=[str(h) for h in sp["hdr"][2:]],
                                   epicentre=(float(g.elat.iloc[0]), float(g.elon.iloc[0]))))
    pickle.dump(G, open(P_.f("graphs"), "wb"))
    n = np.array([len(v["stations"]) for v in G.values()])
    print(f"graphs {len(G)} | stations per graph {n.min()}-{n.max()} | masks {sum(len(v['masks']) for v in G.values()):,} | length scale l = {L:.1f} km")
    return G
