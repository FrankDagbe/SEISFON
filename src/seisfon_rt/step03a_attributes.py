"""Step 3a: station coordinates, epicentre, Vs30 (missing -> inverse-distance mean of the 5 nearest measured stations), azimuth and
scaled features; plus the first (softmax) station pick, which step 3b uses to count stations per earthquake."""
import sys, numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
from .pam_deterministic import kmedoids_pam
from . import paths as P_


def main():
    K = 20
    P = pd.read_csv(P_.f("rec105"), dtype={"evid": str, "sid": str})          # step 1+2 result (10/5)

    # ---------------- station / epicentre coordinates + Vs30 ----------------
    J = pd.read_excel(P_.raw("station_id"), sheet_name="By earthquake", skiprows=[1])
    J["evid"] = J["Earthquake ID"].astype(str); J["sid"] = J["Station ID"].astype(str).str.split(".").str[0]
    J = J.rename(columns={"Station Code": "code", "Station latitude": "slat", "Station longitude": "slon",
                          "Epicentre latitude (JMA)": "elat", "Epicentre longitude (JMA)": "elon"})
    V = pd.read_csv(P_.f("vs30_jp")); V["sid"] = V["Station ID"].astype(str).str.split(".").str[0]
    V["vs"] = pd.to_numeric(V["Vs30"], errors="coerce"); V = V[V.Location.astype(str).str.lower() != "borehole"]
    J = J.merge(V.groupby("sid").vs.median().rename("vs30"), on="sid", how="left")
    C = pd.read_excel(P_.raw("chile_meta"))
    C["evid"] = C.EQID.astype(str); C["sid"] = C.StationID.astype(str)
    C = C.rename(columns={"StationCode": "code", "StationLat": "slat", "StationLon": "slon", "EQLat": "elat", "EQLon": "elon", "Vs30_mps": "vs30"})
    cols = ["evid", "sid", "code", "slat", "slon", "elat", "elon", "vs30"]
    M = pd.concat([J[cols].assign(country="Japan"), C[cols].assign(country="Chile")])
    P = P.merge(M, on=["evid", "sid", "country"], how="left")
    assert P.slat.notna().all(), "missing coordinates"

    # ---------------- Vs30: station-level, impute missing from the 5 nearest measured stations (same country) ----------------
    P["vs30_imputed"] = False
    for c in ("Japan", "Chile"):
        st = P[P.country == c].groupby("sid").agg(lat=("slat", "median"), lon=("slon", "median"), vs=("vs30", "median"))
        known = st.vs.notna().to_numpy(); vs = st.vs.to_numpy(float).copy()
        xy = np.c_[st.lon * 111.195 * np.cos(np.radians(st.lat)), st.lat * 111.195]
        if (~known).any():
            d, idx = NearestNeighbors(n_neighbors=min(5, known.sum())).fit(xy[known]).kneighbors(xy[~known])
            w = 1 / np.maximum(d, 0.1); vs[~known] = (w * st.vs.to_numpy(float)[known][idx]).sum(1) / w.sum(1)
        m = P.country == c; P.loc[m, "vs30"] = P.loc[m, "sid"].map(dict(zip(st.index, vs))); P.loc[m, "vs30_imputed"] = P.loc[m, "sid"].map(dict(zip(st.index, ~known)))
        print(f"{c}: stations {len(st)} | measured Vs30 {known.sum()} | imputed {(~known).sum()}")

    # ---------------- azimuth (epicentre -> station) ----------------
    la1, lo1, la2, lo2 = (np.radians(P[k]) for k in ("elat", "elon", "slat", "slon"))
    P["az"] = np.arctan2(np.sin(lo2 - lo1) * np.cos(la2), np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(lo2 - lo1)) % (2 * np.pi)

    # ---------------- selection: paper's Method B (K-medoids on [az/2pi, R/Rmax, Vs30 scaled, PGA/PGAmax], softmax pick per cluster) ----------------
    TAU, SEED = 0.1, 0                                         # softmax temperature (paper does not state it) and seed
    Rmax, PGAmax = P.repi.max(), P.pga.max(); Vmin, Vmax = P.vs30.min(), P.vs30.max()      # catalogue-wide extrema
    P["u_az"] = P.az / (2 * np.pi); P["u_r"] = P.repi / Rmax; P["u_v"] = (P.vs30 - Vmin) / (Vmax - Vmin); P["u_p"] = P.pga / PGAmax
    rng = np.random.default_rng(SEED)
    P["selected"] = False; P["anchor"] = False
    for (c, e), g in P.groupby(["country", "evid"]):
        a = g.repi.idxmin(); P.loc[a, ["selected", "anchor"]] = True          # anchor = nearest station, always kept
        if len(g) <= K: P.loc[g.index, "selected"] = True; continue
        rest = g.drop(index=a); X = rest[["u_az", "u_r", "u_v", "u_p"]].to_numpy()
        med = kmedoids_pam(X, K - 1); D = np.linalg.norm(X[:, None] - X[None, med], axis=2); lab = D.argmin(1)
        for k in range(K - 1):
            m = rest.index[lab == k]
            if not len(m): continue
            sc = (P.loc[m, "u_p"] - P.loc[m, "u_r"]).to_numpy() / TAU            # favours high PGA and small R
            p = np.exp(sc - sc.max()); p /= p.sum(); P.loc[rng.choice(m, p=p), "selected"] = True
    P.to_csv(P_.f("sel3a"), index=False)
    S = P[P.selected]
    for c in ("Japan", "Chile"):
        a, s = P[P.country == c], S[S.country == c]; g = s.groupby("evid").size()
        print(f"{c}: {a.evid.nunique()} eqs | records {len(a)} -> {len(s)} | stations per eq {g.min()}-{g.max()} | stations used {s.sid.nunique()} of {a.sid.nunique()} | anchors {int(s.anchor.sum())}")
