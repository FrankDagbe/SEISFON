"""
data/sampling.py

Mask sampling pipeline:
  1. Build events_df with splits and magnitude bins
  2. Uniform budget allocation across events
  3. Plan-B redistribution (handle capacity constraints)
  4. Per-event mask-size allocation (anchor-aware combinatorics)
  5. Sample masks from disk with station-balanced sampling

Masking rules:
  - Anchor station is NEVER masked
  - k_max = n_stations // 2  (up to half of ALL stations masked)
  - Combinations are drawn from n_maskable = n_stations - 1 candidates
"""

import math
import gzip
import numpy as np
import pandas as pd
from pathlib import Path


# ── Config ────────────────────────────────────────────────────────────────────

BUDGETS = {"Train": 10_000, "Val": 1_250, "Test": 1_000}

MAG_BINS   = [-np.inf, 5.5, 6.0, 6.5, 7.1, np.inf]
MAG_LABELS = ["≤5.5", "5.6–6.0", "6.1–6.5", "6.6–7.1", ">7.1"]


# ── Step 1: Build events_df ───────────────────────────────────────────────────

def build_events_df(summary_df, event_graphs, train_events, val_events, test_events):
    """
    Build a per-event table with split and magnitude bin assignments.
    """
    def assign_split(eid):
        if eid in train_events: return "Train"
        if eid in val_events:   return "Val"
        if eid in test_events:  return "Test"
        return "UNASSIGNED"

    events_df = (
        summary_df[["event_id", "magnitude"]]
        .drop_duplicates("event_id")
        .query("event_id in @event_graphs")
        .copy()
    )

    events_df["split"]   = events_df["event_id"].apply(assign_split)
    events_df["mag_bin"] = pd.cut(events_df["magnitude"],
                                   bins=MAG_BINS, labels=MAG_LABELS, right=True)

    assert not (events_df["split"] == "UNASSIGNED").any(), "Unassigned events found"
    assert not events_df["mag_bin"].isna().any(), "Events with no mag bin"

    return events_df.reset_index(drop=True)


# ── Step 2: Uniform budget allocation ────────────────────────────────────────

def allocate_uniform(events_df, budgets=BUDGETS):
    """
    Allocate mask budget uniformly across events within each split × mag_bin.
    """
    rows = []
    for (split, mag_bin), df_bin in events_df.groupby(["split", "mag_bin"],
                                                        observed=True):
        n = len(df_bin)
        if n == 0:
            continue
        base, remainder = divmod(budgets[split], n)
        df_bin = df_bin.sort_values("magnitude", ascending=False).reset_index(drop=True)
        allocs = np.full(n, base, dtype=int)
        allocs[:remainder] += 1
        for eid, alloc, mag in zip(df_bin["event_id"], allocs, df_bin["magnitude"]):
            rows.append({"event_id": eid, "split": split, "mag_bin": mag_bin,
                         "magnitude": mag, "masks_allocated_uniform": alloc})
    return pd.DataFrame(rows)


# ── Step 3: Plan-B redistribution ────────────────────────────────────────────

def redistribute_planb(alloc_df, mask_counts, budgets=BUDGETS):
    """
    Redistribute masks from capacity-exhausted events to events with headroom.
    Returns event_level df with columns: requested, allocated, capacity, exhausted, shortfall.
    """
    availability = pd.DataFrame({
        "event_id": list(mask_counts.keys()),
        "capacity": list(mask_counts.values()),
    })

    diag = (alloc_df
            .merge(availability, on="event_id", how="left")
            .rename(columns={"masks_allocated_uniform": "requested"}))

    assert not diag["capacity"].isna().any(), "Missing capacity info for some events"

    event_results = []

    for (split, mag_bin), df_bin in diag.groupby(["split", "mag_bin"], observed=True):
        df_bin = df_bin.copy().reset_index(drop=True)
        df_bin["allocated"]          = df_bin["requested"]
        df_bin["remaining_capacity"] = df_bin["capacity"] - df_bin["allocated"]

        active, exhausted, shortfall = df_bin.index.tolist(), set(), 0

        for i in active.copy():
            if df_bin.loc[i, "allocated"] > df_bin.loc[i, "capacity"]:
                shortfall += df_bin.loc[i, "allocated"] - df_bin.loc[i, "capacity"]
                df_bin.loc[i, "allocated"]          = df_bin.loc[i, "capacity"]
                df_bin.loc[i, "remaining_capacity"] = 0
                exhausted.add(i); active.remove(i)

        while shortfall > 0 and active:
            per_event     = max(1, shortfall // len(active))
            new_shortfall = 0
            for i in active.copy():
                give = min(per_event, df_bin.loc[i, "remaining_capacity"])
                df_bin.loc[i, "allocated"]          += give
                df_bin.loc[i, "remaining_capacity"] -= give
                if give < per_event:
                    new_shortfall += per_event - give
                    exhausted.add(i); active.remove(i)
            shortfall = new_shortfall

        df_bin["exhausted"] = df_bin["remaining_capacity"] == 0
        df_bin["shortfall"] = (df_bin["requested"] - df_bin["allocated"]).clip(lower=0)
        event_results.append(df_bin)

    return pd.concat(event_results, ignore_index=True)


# ── Step 4: Per-event mask-size allocation ────────────────────────────────────

def allocate_mask_sizes(event_level, rep_dataset):
    """
    Allocate the per-event mask budget across mask sizes k.

    Rules:
      - Anchor is never masked → combinations drawn from n_maskable = n_stations - 1
      - k_max = n_stations // 2  (up to half of ALL stations can be masked)
      - Capacity for each k = C(n_maskable, k)
    """
    def _plan(n_stations, K_target):
        if n_stations <= 1:
            return {}
        n_maskable = n_stations - 1
        k_max      = n_stations // 2      # half of total, not half of maskable
        if k_max == 0:
            return {}
        ks       = list(range(1, k_max + 1))
        # Only include k values that are valid given n_maskable candidates
        ks       = [k for k in ks if k <= n_maskable]
        if not ks:
            return {}
        capacity = {k: math.comb(n_maskable, k) for k in ks}
        K_target = min(K_target, sum(capacity.values()))
        base     = K_target // len(ks)
        alloc    = {k: min(base, capacity[k]) for k in ks}
        leftover = K_target - sum(alloc.values())
        while leftover > 0:
            expandable = [k for k in ks if alloc[k] < capacity[k]]
            if not expandable:
                break
            for k in expandable:
                if leftover <= 0:
                    break
                add = min(max(1, leftover // len(expandable)),
                          capacity[k] - alloc[k], leftover)
                alloc[k] += add
                leftover  -= add
        return alloc

    stations_per_event = (
        rep_dataset.groupby("earthquake_id")["station_id"].nunique()
        .reset_index().rename(columns={"earthquake_id": "event_id",
                                        "station_id": "n_stations"})
    )
    merged = event_level.merge(stations_per_event, on="event_id", how="left")

    rows = []
    for _, row in merged.iterrows():
        alloc_k = _plan(int(row["n_stations"]), int(row["allocated"]))
        for k, cnt in alloc_k.items():
            rows.append({"event_id":         int(row["event_id"]),
                         "split":            row["split"],
                         "mag_bin":          row["mag_bin"],
                         "magnitude":        row["magnitude"],
                         "n_stations":       int(row["n_stations"]),
                         "mask_size_k":      k,
                         "n_masks_to_sample": cnt})

    return pd.DataFrame(rows)


# ── Step 5: Sample masks from disk ───────────────────────────────────────────

def _sample_balanced(df_k, n_sample, rng):
    """
    Station-balanced row sampler — vectorised.

    Builds a binary (n_rows × n_stations) indicator matrix once, then
    scores all rows simultaneously via a dot product with the running
    usage vector. O(n_sample × n_rows) vs the naive O(n_sample² × n_rows).
    """
    if n_sample >= len(df_k):
        return df_k.copy()

    split_cols = df_k["masked_station_nums"].str.split(",")
    stations   = sorted({s for row in split_cols for s in row})
    st_idx     = {s: i for i, s in enumerate(stations)}
    n_rows     = len(df_k)
    n_st       = len(stations)

    mat = np.zeros((n_rows, n_st), dtype=np.int32)
    for i, sts in enumerate(split_cols):
        for s in sts:
            mat[i, st_idx[s]] = 1

    usage        = np.zeros(n_st, dtype=np.int32)
    selected_idx = []
    available    = np.ones(n_rows, dtype=bool)

    for _ in range(n_sample):
        scores          = mat[available] @ usage
        min_score       = scores.min()
        avail_positions = np.where(available)[0]
        candidates      = avail_positions[scores == min_score]
        chosen_pos      = rng.choice(candidates)
        selected_idx.append(chosen_pos)
        usage           += mat[chosen_pos]
        available[chosen_pos] = False

    return df_k.iloc[selected_idx].reset_index(drop=True)


def sample_masks_from_disk(plan_b_k_df, mask_dir, output_file, random_seed=42):
    """
    Sample masks from disk according to plan_b_k_df and write to a single .csv.gz.
    """
    mask_dir    = Path(mask_dir)
    output_file = Path(output_file)
    rng         = np.random.default_rng(random_seed)

    plan_df = plan_b_k_df.query("mask_size_k >= 1 and n_masks_to_sample > 0").copy()
    assert not plan_df.empty, "Sampling plan is empty"

    written, event_totals, header_written = 0, {}, False

    with gzip.open(output_file, "wt", newline="") as fout:
        for (event_id, k), group in plan_df.groupby(["event_id", "mask_size_k"]):
            n_needed  = int(group["n_masks_to_sample"].iloc[0])
            mask_file = mask_dir / f"event{event_id}_masks.csv.gz"

            if not mask_file.exists():
                raise FileNotFoundError(f"Missing mask file: {mask_file}")

            df_k     = pd.read_csv(mask_file)
            df_k     = df_k[df_k["num_stations_masked"] == k]
            n_needed = min(n_needed, len(df_k))

            if n_needed == 0:
                print(f"[WARN] Event {event_id}, k={k}: no masks available — skipping.")
                continue

            sampled = _sample_balanced(df_k, n_needed, rng)

            if not header_written:
                fout.write(",".join(sampled.columns) + "\n")
                header_written = True

            sampled.to_csv(fout, header=False, index=False)
            written += len(sampled)
            event_totals[event_id] = event_totals.get(event_id, 0) + len(sampled)
            print(f"[OK] Event {event_id} | k={k} | {len(sampled)}")

    print(f"\nTotal masks written: {written:,} → {output_file}")
    return event_totals
