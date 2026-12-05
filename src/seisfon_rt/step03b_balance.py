"""Step 3b: bring back the three large Chilean earthquakes (M8.8 Maule 2010, M7.9 Valparaiso 1985, M7.6 Chiloe 2016), then
reduce the over-full Chilean bins (4.0-5.0 -> 20, 5.1-5.5 -> 30, 5.6-6.0 -> 30) by event k-medoids on [lat, lon, depth, M, log n]."""
import sys, numpy as np, pandas as pd
from .pam_deterministic import kmedoids_pam
from . import paths as P_


def main():
    K = 20; TAU, SEED = 0.1, 0
    BACK = ["3000071", "3000001", "3001209"]                     # M 8.8 Maule 2010, M 7.9 Valparaiso 1985, M 7.6 Chiloe 2016
    TARGET = {"4.0-5.0": 20, "5.1-5.5": 30, "5.6-6.0": 30}       # Chile only; other bins kept whole
    EDGES, LABS = [3.95, 5.0, 5.5, 6.0, 6.5, 7.0, 10], ["4.0-5.0", "5.1-5.5", "5.6-6.0", "6.1-6.5", "6.6-7.0", ">7.0"]

    P = pd.read_csv(P_.f("sel3a"), dtype={"evid": str, "sid": str})
    # ---------------- 1. bring back the three big Chilean earthquakes (exempt from the station-history rule only) ----------------
    D = pd.read_csv(P_.f("clean"), dtype={"eq": str, "sid": str}); drop = set(zip(D["eq"], D["sid"]))
    E = pd.read_csv(P_.f("eos_cl"), dtype={"eq": str, "sid": str}).rename(columns={"eq": "evid"})
    B = E[E.evid.isin(BACK)]; B = B[[(x, y) not in drop for x, y in zip(B.evid, B.sid)]]; B = B[(B.pga > 0.01) & (B.repi < 400)].copy()
    print("brought back:", B.groupby("evid").size().to_dict())
    assert (B.groupby("evid").size() >= 10).all()
    C = pd.read_excel(P_.raw("chile_meta"))
    C["evid"] = C.EQID.astype(str); C["sid"] = C.StationID.astype(str)
    C = C.rename(columns={"StationCode": "code", "StationLat": "slat", "StationLon": "slon", "EQLat": "elat", "EQLon": "elon", "Vs30_mps": "vs30"})
    B = B.merge(C[["evid", "sid", "code", "slat", "slon", "elat", "elon", "vs30"]], on=["evid", "sid"], how="left"); B["country"] = "Chile"; B["vs30_imputed"] = B.vs30.isna()
    la1, lo1, la2, lo2 = (np.radians(B[k]) for k in ("elat", "elon", "slat", "slon"))
    B["az"] = np.arctan2(np.sin(lo2 - lo1) * np.cos(la2), np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(lo2 - lo1)) % (2 * np.pi)
    # same Method-B selection, same catalogue-wide extrema as step 3
    Rmax, PGAmax, Vmin, Vmax = P.repi.max(), P.pga.max(), P.vs30.min(), P.vs30.max()
    B["u_az"] = B.az / (2 * np.pi); B["u_r"] = B.repi / Rmax; B["u_v"] = ((B.vs30 - Vmin) / (Vmax - Vmin)).clip(0, 1); B["u_p"] = (B.pga / PGAmax).clip(0, 1)
    rng = np.random.default_rng(SEED); B["selected"] = False; B["anchor"] = False
    for e, g in B.groupby("evid"):
        a = g.repi.idxmin(); B.loc[a, ["selected", "anchor"]] = True
        if len(g) <= K: B.loc[g.index, "selected"] = True; continue
        rest = g.drop(index=a); X = rest[["u_az", "u_r", "u_v", "u_p"]].to_numpy()
        med = kmedoids_pam(X, K - 1); lab = np.linalg.norm(X[:, None] - X[None, med], axis=2).argmin(1)
        for k in range(K - 1):
            m = rest.index[lab == k]
            if len(m):
                sc = (B.loc[m, "u_p"] - B.loc[m, "u_r"]).to_numpy() / TAU; p = np.exp(sc - sc.max()); p /= p.sum(); B.loc[rng.choice(m, p=p), "selected"] = True
    B["brought_back"] = True; P["brought_back"] = False
    P = pd.concat([P, B[[c for c in P.columns if c in B.columns]]], ignore_index=True)

    # ---------------- 2. event-level K-medoids to reduce the over-full Chilean bins ----------------
    S = P[P.selected]
    EV = S.groupby(["country", "evid"]).agg(M=("mag", "first"), n=("sid", "size"), lat=("elat", "first"), lon=("elon", "first")).reset_index()
    dep = C.groupby("evid").Depth_km.first(); EV["depth"] = EV.evid.map(dep)
    EV["bin"] = pd.cut(EV.M, EDGES, labels=LABS).astype(str); EV["kept"] = True
    for b, k in TARGET.items():
        g = EV[(EV.country == "Chile") & (EV.bin == b)]
        X = np.c_[g.lat, g.lon, g.depth, g.M, np.log(g.n)]; X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)   # z-scores within the bin
        keep = g.index[kmedoids_pam(X, k)]; EV.loc[g.index.difference(keep), "kept"] = False
        print(f"Chile {b}: {len(g)} -> {len(keep)} | depth median {g.depth.median():.0f} -> {EV.loc[keep].depth.median():.0f} km | "
              f"lat range {g.lat.min():.1f}..{g.lat.max():.1f} -> {EV.loc[keep].lat.min():.1f}..{EV.loc[keep].lat.max():.1f} | stations median {g.n.median():.0f} -> {EV.loc[keep].n.median():.0f}")
    EV.to_csv(P_.f("events3b"), index=False)
    keepE = set(zip(EV[EV.kept].country, EV[EV.kept].evid))
    P["event_kept"] = [(c, e) in keepE for c, e in zip(P.country, P.evid)]
    P.to_csv(P_.f("sel3b"), index=False)

    K2 = EV[EV.kept]
    print("\nEARTHQUAKES PER COUNTRY AND BIN (after balancing)")
    print(pd.crosstab(K2.country, pd.Categorical(K2.bin, LABS), margins=True))
    F = P[P.selected & P.event_kept]
    for c in ("Japan", "Chile"):
        f = F[F.country == c]; deg = f.groupby("sid").evid.nunique()
        print(f"{c}: {f.evid.nunique()} eqs | {len(f)} records | {f.sid.nunique()} stations | stations now in < 5 earthquakes: {(deg < 5).sum()}")
