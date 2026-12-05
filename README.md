# SEISFON

Code, trained model and supplementary material for the letter on SEISFON, a real-time graph model that estimates response spectra at uninstrumented locations while an earthquake is still being recorded.

At each observation window (3 to 60 s every 3 s, and the end of shaking) SEISFON takes the spectra recorded so far at the triggered stations of a network and estimates PGA and S_a(T) at 85 periods at stations whose records are withheld (masked stations). It receives no source information.

## What is here

| Folder | Content | Needs the data? |
|---|---|---|
| `results/` | The numbers behind every table of the letter and of the response: SEISFON on the three sets, benchmarks, ablation, per-earthquake results, robustness experiments, and the values behind the supplementary figures | No |
| `notebooks/01_results_tables.ipynb` | Shows all tables from `results/` | No |
| `notebooks/02_supplementary_figures.ipynb` | Draws supplementary figures S1 to S7 | No |
| `supplementary/` | `plot_supplementary.py` and the figures it draws (PDF and PNG) | No |
| `weights/` | The trained model as one compiled file, the list of stations with a learned station term, and the input scaling | No |
| `src/seisfon_rt/` | The loader of the trained model, the scoring code and the data-preparation steps | No |
| `notebooks/03_run_seisfon.ipynb` | Loads the trained model and scores it on the masked stations | Yes |
| `data/` | Empty. `data/README.md` says where the records come from | |

The notebooks are stored already run, so every output can be read without running anything.

## Quick start

```
pip install -r requirements.txt
python supplementary/plot_supplementary.py        # redraws figures S1 to S7 from results/supplementary_values.csv
jupyter notebook notebooks/01_results_tables.ipynb
```

Loading the trained model:

```python
import sys; sys.path.insert(0, "src")
from seisfon_rt.load import load_seisfon
model = load_seisfon()          # weights/seisfon_model.pt, the compiled trained model (CPU)
# estimates = model(batch)       # batch = Data(...).batch(...), see notebooks/03_run_seisfon.ipynb
```

## Supplementary figures

All seven are in `supplementary/figures`. Every box is drawn across the test earthquakes: the box spans the 25th to 75th percentile, the white line is the median, and the whiskers reach the furthest values within 1.5 times that span.

| Figure | What it shows |
|---|---|
| S1 | R2 at each observation window for PGA, S_a(T = 0.5 s) and S_a(T = 1.0 s) |
| S2 | R2 against (a) epicentral distance and (b) distance to the centroid of the hull of triggered stations, for masked stations inside the hull (interpolation) and outside it (extrapolation) |
| S3 | Mean absolute error in ln units against distance to that centroid, interpolation and extrapolation |
| S4 | Mean absolute error of ln PGA against the distance of the masked station from the edge of the hull, for four time ranges; the white dot is the value of the whole test set |
| S5 | (a) R2 and (b) RMSE of the test earthquakes by magnitude bin, SEISFON beside kriging with station history |
| S6 | The same by country |
| S7 | R2 at each observation window for SEISFON, kriging with station history and inverse-distance weighting |

## Data

The strong-motion records are not redistributed here. The Japanese records belong to NIED (K-NET and KiK-net) and must be obtained from NIED under its terms of use. `data/README.md` lists the sources and the files the data-preparation steps expect. With those files in place, steps 1 to 6 in `src/seisfon_rt` rebuild the event graphs and `notebooks/03_run_seisfon.ipynb` reproduces the scores.

Files in `results/` hold one value per earthquake, per observation window or per group of earthquakes. None holds a record or a value for an individual station.

## How the scores are defined

- All errors are in natural-log units of ln(S_a + 1e-4 g).
- R2 is computed per ordinate over the masked-station records at one observation window, then averaged over the 86 ordinates and the 21 windows.
- Bias is estimate minus record. sigma is the standard deviation of the ln error, so RMSE^2 = bias^2 + sigma^2.
- 95 % ranges come from 2,000 bootstrap draws of whole earthquakes. Differences between methods are paired over the same draws.
- Per-earthquake R2 (written R*2) divides the squared error of one earthquake by the variance of the recorded values over the whole test set at the same window and ordinate, as in Figs. 2(c) and 2(d) of the letter.
- The model is selected on the validation earthquakes only. The test earthquakes are used once, for the reported scores.

## Applying the model to other records

`weights/station_index.csv` gives the index of every station that has a learned station term. A station that is not in the list takes index 0 and is estimated without a station term. `weights/normalisation.json` holds the scaling of V_S30 and of the edge features, fixed from the training earthquakes, and the length scale of the edge features.
