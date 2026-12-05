import numpy as np
import pandas as pd

from ..utils.weighting import softplus, weight_distance, weight_pga


# ── K-Medoids (PAM) ──────────────────────────────────────────────────────────

def kmedoids_pam(data, k, max_iter=300, random_state=42):
    rng = np.random.default_rng(random_state)
    n   = data.shape[0]

    if n <= k:
        return np.arange(n)

    dist_matrix = np.linalg.norm(data[:, None, :] - data[None, :, :], axis=2)
    medoids     = rng.choice(n, size=k, replace=False)

    for _ in range(max_iter):
        updated  = False
        old_cost = np.sum(np.min(dist_matrix[:, medoids], axis=1))

        for i in range(k):
            for c in range(n):
                if c in medoids:
                    continue
                new_medoids = medoids.copy()
                new_medoids[i] = c
                new_cost = np.sum(np.min(dist_matrix[:, new_medoids], axis=1))
                if new_cost < old_cost:
                    medoids  = new_medoids
                    old_cost = new_cost
                    updated  = True

        if not updated:
            break

    return np.sort(medoids)


# ── Normalization ─────────────────────────────────────────────────────────────

def compute_global_normalization(combined_dataset):
    return {
        "distance_max": combined_dataset["epicentral_distance_km"].max(),
        "pga_max":      combined_dataset["pga"].max(),
        "vs30_min":     combined_dataset["Vs30"].min(),
        "vs30_max":     combined_dataset["Vs30"].max(),
    }


# ── Feature matrices ──────────────────────────────────────────────────────────

def build_feature_matrices(event_id, combined_dataset, global_norms):
    event_data = combined_dataset[
        combined_dataset["earthquake_id"] == event_id
    ].reset_index(drop=True)

    R       = event_data["epicentral_distance_km"].to_numpy()
    PGA     = event_data["pga"].to_numpy()
    Vs30    = event_data["Vs30"].to_numpy()
    azimuth = event_data["azimuth_rad"].to_numpy()

    R_norm       = R / global_norms["distance_max"]
    PGA_norm     = PGA / global_norms["pga_max"]
    Vs30_norm    = (Vs30 - global_norms["vs30_min"]) / (global_norms["vs30_max"] - global_norms["vs30_min"])
    azimuth_norm = azimuth / (2.0 * np.pi)

    w_R          = weight_distance(R)
    w_PGA        = weight_pga(PGA)
    w_importance = w_R * w_PGA

    raw_features      = np.column_stack([azimuth_norm, R_norm, Vs30_norm, PGA_norm])
    weighted_features = np.column_stack([azimuth_norm, R_norm * w_R, Vs30_norm, PGA_norm * w_PGA])

    return {
        "event_data":        event_data,
        "raw_features":      raw_features,
        "weighted_features": weighted_features,
        "w_importance":      w_importance,
    }


def prepare_all_events(combined_dataset):
    global_norms = compute_global_normalization(combined_dataset)
    return {
        eid: build_feature_matrices(eid, combined_dataset, global_norms)
        for eid in combined_dataset["earthquake_id"].unique()
    }


# ── Method A: Weighted K-medoids ──────────────────────────────────────────────

def select_representatives_kmedoids(prepared_events, k=20):
    reps = {}
    for eid, data in prepared_events.items():
        event_data = data["event_data"]
        if len(event_data) <= k:
            reps[eid] = list(event_data["station_id"])
            continue
        idx      = kmedoids_pam(data["weighted_features"], k=k)
        reps[eid] = event_data["station_id"].iloc[idx].tolist()
    return reps


# ── Method B: Geometry K-medoids + importance sampling ───────────────────────

def select_representatives_kmedoids_importance(prepared_events, k=20, random_state=42):
    rng  = np.random.default_rng(random_state)
    reps = {}

    for eid, data in prepared_events.items():
        event_data = data["event_data"]
        feats      = data["raw_features"]
        w_imp      = data["w_importance"]

        if len(event_data) <= k:
            reps[eid] = list(event_data["station_id"])
            continue

        medoids     = kmedoids_pam(feats, k=k)
        dist_matrix = np.linalg.norm(feats[:, None, :] - feats[medoids][None, :, :], axis=2)
        labels      = np.argmin(dist_matrix, axis=1)

        chosen = []
        for c in range(k):
            members = np.where(labels == c)[0]
            if len(members) == 0:
                continue
            probs = w_imp[members]
            probs = probs / probs.sum() if probs.sum() > 0 else None
            chosen.append(rng.choice(members, p=probs))

        reps[eid] = event_data["station_id"].iloc[chosen].tolist()

    return reps


# ── Build representative dataset ──────────────────────────────────────────────

def build_rep_dataset(combined_dataset, representative_sets):
    rows = [
        combined_dataset[
            (combined_dataset["earthquake_id"] == eid) &
            (combined_dataset["station_id"].isin(stations))
        ]
        for eid, stations in representative_sets.items()
    ]
    return pd.concat(rows, ignore_index=True)
