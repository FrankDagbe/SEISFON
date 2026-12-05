"""Step 5: masks, using the ORIGINAL sampling.py functions (uniform budget -> Plan-B equal-share redistribution ->
equal spread over mask sizes k = 1..n//2 -> station-balanced sampler), with bins = country x magnitude.
Only change: masks are not all written to disk first; for each (event, k) the candidate pool is ALL combinations when
there are <= POOL of them, otherwise POOL distinct random combinations (same distribution, no multi-GB files)."""
import sys, math, itertools, time, numpy as np, pandas as pd
from . import paths as P_
from .orig import sampling as S


def main():
    POOL = 20000
    EV = pd.read_csv(P_.f("split"), dtype={"evid": str})
    P = pd.read_csv(P_.f("sel3c"), dtype={"evid": str, "sid": str}); P = P[P.selected & P.event_kept]
    LABS = ["4.0-5.0", "5.1-5.5", "5.6-6.0", "6.1-6.5", "6.6-7.0", ">7.0"]
    events_df = pd.DataFrame({"event_id": EV.evid.astype(int), "magnitude": EV.M, "split": EV.split, "mag_bin": EV.country + " " + EV.bin})
    stations = {int(e): pd.concat([g[g.anchor], g[~g.anchor]]) for e, g in P.groupby("evid")}   # anchor first
    cap = {}
    for e, g in stations.items():
        n = len(g); cap[e] = sum(math.comb(n - 1, k) for k in range(1, n // 2 + 1))
    # 1-3: original allocation + redistribution (per split x country-magnitude bin)
    alloc = S.allocate_uniform(events_df, budgets=S.BUDGETS)
    lvl = S.redistribute_planb(alloc, cap, budgets=S.BUDGETS)
    rep = P.assign(evid=P.evid.astype(int)).rename(columns={"evid": "earthquake_id", "sid": "station_id"})
    plan = S.allocate_mask_sizes(lvl, rep)
    # 4: station-balanced sampling per (event, k), original _sample_balanced
    rng = np.random.default_rng(42); rows = []; t0 = time.time()
    for (e, k), grp in plan.query("n_masks_to_sample > 0").groupby(["event_id", "mask_size_k"]):
        need = int(grp.n_masks_to_sample.iloc[0]); g = stations[e]; sids = g.sid.tolist(); anchor = sids[0]; cand = sids[1:]
        if math.comb(len(cand), k) <= POOL:
            combos = list(itertools.combinations(cand, k))
        else:
            seen = set()
            while len(seen) < POOL: seen.add(tuple(sorted(rng.choice(cand, k, replace=False))))
            combos = sorted(seen)                                     # sorted: same result on every machine
        df_k = pd.DataFrame({"masked_station_nums": [",".join(c) for c in combos]})
        smp = S._sample_balanced(df_k, min(need, len(df_k)), rng)
        for m in smp.masked_station_nums:
            rows.append(dict(event_id=e, mask_size_k=k, masked_station_nums=m, anchor=anchor))
    M = pd.DataFrame(rows).merge(events_df, on="event_id"); M["country"] = M.mag_bin.str.split(" ").str[0]; M["bin"] = M.mag_bin.str.split(" ", n=1).str[1]
    M.to_csv(P_.f("masks"), index=False, compression="gzip")
    print(f"masks sampled: {len(M):,} in {time.time() - t0:.0f} s")
    # checks
    assert not M.duplicated(["event_id", "masked_station_nums"]).any(), "duplicate masks"
    assert all(a not in m.split(",") for a, m in zip(M.anchor, M.masked_station_nums)), "anchor masked"
    nst = {e: len(g) for e, g in stations.items()}
    assert all(k <= nst[e] // 2 for e, k in zip(M.event_id, M.mask_size_k)), "mask too large"
    print("checks: no duplicates, anchor never masked, every mask <= n/2  -> OK")
    pd.set_option("display.width", 220)
    print("\nMASKS per country, magnitude bin and split (budget 10,000 / 1,250 / 1,000 per cell)")
    print(pd.crosstab([M.country, M.split], pd.Categorical(M.bin, LABS)).to_string())
    sh = lvl.groupby(["split", "mag_bin"]).agg(req=("requested", "sum"), got=("allocated", "sum"), cap=("capacity", "sum")).reset_index()
    print("\ncells that could not reach the budget (capacity too small):"); print(sh[sh.got < sh.req].to_string(index=False))
    # station balance within each event (as plot_station_mask_balance): spread of how often each station is masked, normalised
    long = M.assign(st=M.masked_station_nums.str.split(",")).explode("st")
    cnt = long.groupby(["event_id", "st"]).size().rename("n").reset_index(); cnt["rel"] = cnt.n / cnt.groupby("event_id").n.transform("mean")
    q = cnt.groupby("event_id").rel.agg(lambda s: s.max() - s.min())
    print(f"\nstation balance: relative masking frequency per event, median range {q.median():.2f} (0 = perfectly even); widest {q.max():.2f}")
    print("mask sizes used per event: k = 1 .. n//2, masks per size:", plan.groupby("mask_size_k").n_masks_to_sample.sum().to_dict())
