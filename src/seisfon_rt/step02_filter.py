"""Step 2: drop the records flagged in the sanity check, keep PGA > 0.01 g and Repi < 400 km, then the iterative
bipartite rule: every earthquake keeps >= 10 stations and every station >= 5 earthquakes (per country, repeated until stable).

The cleaning list is a fixed file (data/interim/cleaning_list.csv). It came from the sanity check:
  L1  25 Chilean C20O records carrying another station's coordinates; 2 C25O records with implausible PGA (3001614, 3001617)
  L2  per record, on the 60 s row: amount > 5 sigma (leave-one-out) at PGA or Sa(1 s); arrival time > 4 sigma (Tr space);
      half of the shaking within 3 s at > 60 km; no shaking.   Japan 14 records, Chile 272.
"""
import pandas as pd
from . import paths as P

MIN_ST, MIN_EQ, PGA_MIN, R_MAX = 10, 5, 0.01, 400.0


def main():
    D = pd.read_csv(P.f("clean"), dtype={"eq": str, "sid": str}); drop = set(zip(D.country, D["eq"], D.sid))
    out = []
    for c, key in (("Japan", "eos_jp"), ("Chile", "eos_cl")):
        E = pd.read_csv(P.f(key), dtype={"eq": str, "sid": str}).rename(columns={"eq": "evid"}); E["country"] = c; n0 = len(E)
        E = E[[(c, a, b) not in drop for a, b in zip(E.evid, E.sid)]]; n1 = len(E)
        E = E[(E.pga > PGA_MIN) & (E.repi < R_MAX)]; n2 = len(E)
        while True:                                                      # bipartite rule until nothing changes
            n = len(E)
            E = E[E.groupby("evid").sid.transform("size") >= MIN_ST]
            E = E[E.groupby("sid").evid.transform("size") >= MIN_EQ]
            if len(E) == n: break
        out.append(E)
        print(f"{c}: records {n0} -> cleaned {n1} -> PGA/distance {n2} -> 10/5 rule {len(E)} | earthquakes {E.evid.nunique()} | stations {E.sid.nunique()}")
    R = pd.concat(out)[["evid", "sid", "repi", "mag", "pga", "sa001", "maxsa", "grow", "country"]]
    R.to_csv(P.f("rec105"), index=False)
    return R
