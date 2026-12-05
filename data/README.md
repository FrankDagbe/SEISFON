# Data

No record is stored in this repository.

## Sources

- **Japan.** K-NET and KiK-net strong-motion records of the National Research Institute for Earth Science and Disaster Resilience (NIED). Registration and acceptance of the NIED terms of use are required: https://www.kyoshin.bosai.go.jp
- **Chile.** Strong-motion records as described in the letter.
- **Site properties of the Japanese stations** used in the analysis of the learned station terms: C. Zhu et al., "An open-source site database of strong-motion stations in Japan: K-NET and KiK-net (v1.0.0)," Earthquake Spectra, vol. 37, 2021.

## What the data-preparation steps expect

The steps in `src/seisfon_rt` start from cumulative response spectra already computed from the records: one workbook per earthquake, one sheet per ordinate (PGA and 85 periods), one row per station, one column per observation window (3 to 60 s every 3 s, and the end of shaking). Computing those spectra from the waveforms is not part of this repository.

Place the inputs in `data/raw` under the names listed in `src/seisfon_rt/paths.py`, then run steps 1 to 6 in order (`step01_read` to `step06_graphs`). Step 6 writes `data/processed/event_graphs_rt.pkl`, the file that `notebooks/03_run_seisfon.ipynb` reads.

| Step | What it does |
|---|---|
| 1 | Reads the spectra workbooks |
| 2 | Removes flagged records; keeps PGA above 0.01 g and epicentral distance below 400 km; at least 10 stations per earthquake and 5 earthquakes per station |
| 3 | Station attributes, balancing of the Chilean magnitude bins, and selection of up to 20 stations per earthquake |
| 4 | Train, validation and test sets, by earthquake |
| 5 | Masked-station sets |
| 6 | One graph per earthquake, measured from the reference station |
