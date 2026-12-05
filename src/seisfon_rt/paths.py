"""Every file the pipeline reads or writes, in one place, with what it is and the name it had before this package."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW, INTERIM, PROCESSED, OUT = ROOT / "data" / "raw", ROOT / "data" / "interim", ROOT / "data" / "processed", ROOT / "outputs"

# ---- raw inputs from the supervisor: (new name, accepted old names, what it is) ----
RAW_FILES = {
    "spectra_jp": ("step_04_cumulative_spectra_Japan.zip", ["step_04_cumulative_spectra_v2.zip"],
                   "Japan step-4 cumulative spectra: one workbook per earthquake (163), 86 period sheets, rows = stations, columns 3..60 s + EoS"),
    "spectra_cl": ("step_04_cumulative_spectra_Chile.zip", ["step_04_cumulative_spectra_2.zip"],
                   "Chile step-4 cumulative spectra: one workbook per earthquake (984, IDs 3000001...), same layout as Japan"),
    "station_id": ("SEISFON_with_station_ID.xlsx", [],
                   "Japan records: station codes, coordinates, JMA epicentre (sheet 'By earthquake')"),
    "chile_meta": ("Chile_All_Records_Metadata.xlsx", [],
                   "Chile records: station codes, coordinates, Vs30, epicentre, depth"),
    "rotd_jp":    ("Japan-RotDxx_PROC_BC_v04.xlsx", [],
                   "Japan RotD workbook: sheet 'RotD50' gives station Vs30 (surface/borehole)"),
}
def raw(key): return RAW / RAW_FILES[key][0]

# ---- produced files: (path, what it is, name it had during development) ----
FILES = {
    # step 1
    "spec_jp":   (INTERIM / "spectra_Japan.pkl", "step 1: every Japan workbook read into arrays (stations x 21 times x 86 periods)", "jp.pkl"),
    "spec_cl":   (INTERIM / "spectra_Chile.pkl", "step 1: every Chile workbook read into arrays", "cl.pkl"),
    "eos_jp":    (INTERIM / "eos_Japan.csv", "step 1: one row per Japan record at end of shaking (PGA, Sa 0.01 s, max Sa, EoS/60 s growth)", "Japan_eos.csv"),
    "eos_cl":    (INTERIM / "eos_Chile.csv", "step 1: same for Chile", "Chile_eos.csv"),
    "vs30_jp":   (INTERIM / "vs30_Japan.csv", "step 1: Japan station Vs30 from the RotD50 sheet", "japan_vs30_src.csv"),
    # step 2
    "clean":     (INTERIM / "cleaning_list.csv", "step 2: the 286 records dropped in the sanity check, with the rule for each (fixed list)", "cleaning_list_v3.csv"),
    "rec105":    (PROCESSED / "records_10_5.csv", "step 2: records after cleaning, PGA > 0.01 g, Repi < 400 km and the 10 stations / 5 earthquakes rule", "selection_10_5_v1.csv"),
    # step 3
    "sel3a":     (PROCESSED / "stations_attributes.csv", "step 3a: records + coordinates, Vs30 (imputed where missing), azimuth, scaled features", "selection_step3_pga_v1.csv"),
    "sel3b":     (PROCESSED / "stations_balanced.csv", "step 3b: 3 large Chilean earthquakes brought back; Chile balanced by event k-medoids (event_kept)", "selection_step3b_balanced_v1.csv"),
    "events3b":  (PROCESSED / "events_balanced.csv", "step 3b: one row per earthquake with bin and kept flag", "events_balanced_v1.csv"),
    "sel3c":     (PROCESSED / "stations_selected.csv", "step 3c: final stations per earthquake = anchor + 19 by the original Method B (selected, anchor)", "selection_step3c_orig_v1.csv"),
    # step 4-6
    "split":     (PROCESSED / "events_split.csv", "step 4: Train / Val / Test per earthquake, spread over magnitude in each country x bin", "events_split_v2.csv"),
    "masks":     (PROCESSED / "masks.csv.gz", "step 5: hidden-station sets (masks) per earthquake, original budgets and sampler", "masks_v1.csv.gz"),
    "graphs":    (PROCESSED / "event_graphs_rt.pkl", "step 6: one graph per earthquake, measured from the anchor (no source info), masks inside", "event_graphs_rt_v4.pkl"),
    # final model
    "best":      (ROOT / "outputs" / "model" / "seisfon_rt_best.pt", "final SEISFON-RT weights (SiLU, best by Val): Train 0.913 / Val 0.902 / Test 0.878", "seisfon_search_best.pt"),
}
def f(key): return FILES[key][0]
for d in (RAW, INTERIM, PROCESSED, OUT, OUT / "model"): d.mkdir(parents=True, exist_ok=True)


def best_weights():
    """Path of the final weights; on first use, copies seisfon_search_best.pt from the project folder if it is still there."""
    p = f("best")
    if not p.exists() and (ROOT / "seisfon_search_best.pt").exists():
        import shutil; shutil.copy2(ROOT / "seisfon_search_best.pt", p); print(f"copied seisfon_search_best.pt -> {p.relative_to(ROOT)}")
    return p
