# PI-ANN-NGAW3

Physics-informed artificial neural network (PI-ANN) models for the joint prediction of 48 spectral and non-spectral
ground-motion intensity measures of the horizontal and vertical components, developed from the NGA-West3 database.

This repository contains the code and the trained model of the article

> Lallawmawma C, Gupta RK, Gogoi A, Sharma ML, Chopra S. *Physics-Informed ANN Models for Multi-Component Prediction
> of Spectral and Non-Spectral Ground-Motion Intensity Measures Using NGA-West3.* Submitted to Computers & Geosciences.

## What the model predicts

For a scenario (magnitude, distances, VS30, depth to 1 km/s, rupture depth, hypocentral depth, dip, style of faulting),
the model gives the median and the total standard deviation (natural log) of

| Component | Intensity measures |
|---|---|
| Horizontal (RotD50 spectra; geometric mean of H1 and H2 for the other measures) | PGA, PGV, PSA at 18 periods (0.01–10 s), Arias intensity (Ia), CAV, D5-75, D5-95 |
| Vertical | the same 24 measures |

Units: PGA and PSA in g, PGV in cm/s, Ia and CAV in m/s, durations in s.

The median is the physics-based mixed-effects backbone plus the mean correction of an ensemble of five networks,
which are trained with earthquake and station random effects and with a penalty that keeps the magnitude and distance
scaling monotonic and reverts the correction to the backbone outside the data.

## Quick use of the trained model

Only NumPy is needed:

```bash
python predict/pi_ann_predict.py --M 6.5 --R 10 --vs30 400 --mech reverse
```

Options: `--rjb`, `--rx`, `--ztor`, `--zhyp`, `--dip`, `--dZ1` (Z1 minus its VS30-based mean, km) and `--pgar`
(rock PGA in g; by default computed from BSSA14). Inside Python:

```python
import sys; sys.path.insert(0, "predict")
from pi_ann_predict import predict
out = predict(M=6.5, R=10, vs30=400, mech="reverse")    # {name: (median, sigma)}
```

The model was developed for shallow-crustal earthquakes with M 4–7.9 and rupture distances up to 300 km; use outside
this range is extrapolation, and the regional differences found in the article are not included in the median.

## Repository layout

```
data/records.csv        NGA-West3 identifiers (motion_id, event_id, station_id) of the 74,986 records used
data/ngawest3/          place the NGA-West3 flatfiles here (not included, see below)
model/pi_ann_ngaw3.npz  trained model: backbone coefficients, five network ensembles, variance components
predict/                stand-alone predictor (NumPy only)
scripts/                full analysis pipeline
work/, results/         created by the scripts (intermediate files, tables, figures)
```

## Reproducing the study

### 1. Data

The ground-motion data are **not redistributed** here. Download the NGA-West3 flatfiles (release of 19 September 2025)
from the NGA-West3 project (Buckreis and Stewart 2025, https://doi.org/10.34948/N3D30R) and copy these files to
`data/ngawest3/`:

```
NGA_West3_RotD50_Flatfile_20250919.csv
NGA_West3_V_Flatfile_20250919.csv
NGA_West3_H1_Flatfile_20250919.csv
NGA_West3_H2_Flatfile_20250919.csv
```

`data/records.csv` fixes the record selection of the article (shallow-crustal moment-magnitude earthquakes with
M ≥ 4, Rrup ≤ 300 km, 100 ≤ VS30 ≤ 2000 m/s, positive Ia and CAV of both horizontal components, no late P-wave
trigger, BSSA14 median PGA ≥ 0.0005 g and consistent horizontal components; see Section 2 of the article).

### 2. Environment

```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

All models were trained on a CPU; set the number of threads in `scripts/config.py` (`N_THREADS`).

### 3. Pipeline

Run the scripts from the `scripts/` folder in this order:

| Step | Script | Output |
|---|---|---|
| 1 | `01_build_dataset.py` | `work/data.parquet`: predictors and 48 log intensity measures with usability masks |
| 2 | `02_backbone.py` | mixed-effects physics backbone for all 48 measures |
| 3 | `03_tune.py`, `03b_tune.py` | hyper-parameter search on one event-grouped split |
| 4 | `04_diagnosis.py` | gradient-boosted trees and SHAP diagnosis of the backbone residuals |
| 5 | `05_cv.py` | event-grouped 5-fold cross-validation of the backbone, NN, hybrid and PI-ANN |
| 6 | `06_extrap.py` | magnitude and distance extrapolation and leave-one-region-out tests |
| 7 | `07_final.py` | final five-seed PI-ANN ensemble and variance components |
| 8 | `14_physics.py` | monotonicity check over the extended domain |
| 9 | `17_extra.py random`, `ngaw2`, `ablation`, `learning`, `region` | random split, NGA-West2 comparison (needs OpenQuake), ablation, learning curve, region input |
| 10 | `15_tables.py`, `16_export.py` | tables and export of the trained model to `model/` |
| 11 | `10_fig_schematic.py`, `11_fig_data.py`, `12_fig_cv.py`, `13_figs.py all`, `18_figs_extra.py` | figures in `results/figures/` |

The full pipeline takes several hours on a multi-core CPU; the cross-validation, extrapolation and ablation steps
are the longest. `config.py` holds the network settings selected in step 3 (three hidden layers of 96 units, penalty
weights) and the training schedule.

Shared code: `ml_common.py` (data loading, backbone, PI-ANN with random effects and physics penalty, evaluation),
`gmm_iacav.py` (functional form of the backbone), `paths.py` (folders), `figstyle.py` (figure style).

## Citation

Please cite the article above and this software (see `CITATION.cff`; the archived version has a Zenodo DOI).

## Licence

MIT (see `LICENSE`). The NGA-West3 data are subject to the terms of the NGA-West3 project.
