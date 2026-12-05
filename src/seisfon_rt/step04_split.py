"""Step 4: Train / Val / Test by earthquake. In every country x magnitude bin, earthquakes are sorted by M; Test takes evenly
spaced positions, Val the positions shifted by a quarter block (both span the bin; smallest and largest stay in Train).
Then four agreed swaps."""
import numpy as np, pandas as pd
from . import paths as P_
SWAPS = {"2000366": "Test", "2000839": "Val", "3000134": "Test", "3000001": "Train"}


def main():
    EV = pd.read_csv(P_.f("events3b"), dtype={"evid": str}); EV = EV[EV.kept].copy()
    LABS = ["4.0-5.0", "5.1-5.5", "5.6-6.0", "6.1-6.5", "6.6-7.0", ">7.0"]
    EV["split"] = "Train"
    for (c, b), g in EV.groupby(["country", "bin"]):
        g = g.sort_values(["M", "evid"]); n = len(g)                       # sorted by magnitude (ties: event ID)
        nv = nt = max(1, int(round(0.15 * n))) if n >= 3 else 0
        # evenly spaced positions through the magnitude-sorted list: test at the centres of nt equal blocks,
        # validation at the centres shifted by a quarter block -> both span the bin's range; the smallest and largest stay in Train
        tpos = [int((i + 0.5) * n / nt) for i in range(nt)]
        vpos = []
        for i in range(nv):
            p = int((i + 0.5) * n / nv + 0.25 * n / nv) % n
            while p in tpos or p in vpos or p in (0, n - 1): p = (p + 1) % n
            vpos.append(p)
        EV.loc[g.index[tpos], "split"] = "Test"; EV.loc[g.index[vpos], "split"] = "Val"
    # agreed swaps so each country has a very large earthquake in Test (Japan M8.0, Chile M8.2) and the next one in Val / Train
    for e, sp in SWAPS.items(): EV.loc[EV.evid == e, "split"] = sp
    EV.to_csv(P_.f("split"), index=False)

    pd.set_option("display.width", 220)
    print("EARTHQUAKES per country, bin and split")
    print(pd.crosstab([EV.country, EV.split], pd.Categorical(EV.bin, LABS), margins=True))
    print("\nMAGNITUDES in each split (min / median / max) per country and bin")
    t = EV.groupby(["country", "bin", "split"]).M.agg(lambda s: f"{s.min():.1f} / {s.median():.1f} / {s.max():.1f}").unstack("split")[["Train", "Val", "Test"]]
    print(t.reindex(LABS, level=1).to_string())
    print("\nOVERALL magnitude per split")
    print(EV.groupby(["country", "split"]).M.describe()[["count", "min", "25%", "50%", "75%", "max"]].round(2).to_string())
    print("\nlargest earthquake of each country goes to:", EV.loc[EV.groupby("country").M.idxmax(), ["country", "evid", "M", "split"]].to_string(index=False))
