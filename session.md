# Session Notes

## What was created

### Data

| File | Rows | Notes |
|---|---|---|
| `data/training.csv` | 250 | Labelled samples used to fit the model |
| `data/test.csv` | 60 | Labelled held-out samples for evaluation |
| `data/demo.csv` | 10 | Unlabelled samples (no `price` column) for inference demo |

Data is **contrived** via `generate_data.py`. Prices are computed from a
per-ZIP price-per-sqft base, a year-built multiplier (newer = slight premium),
a diminishing-returns discount for large homes, and 7% Gaussian noise.

Ten ZIP codes are used, covering a spread of US metros and price ranges
(e.g. `10001` NYC ~$900/sqft, `77001` Houston ~$155/sqft).

### Python scripts

| Script | Purpose |
|---|---|
| `generate_data.py` | Re-generate all three CSV files |
| `model.py` | Pipeline definition (OneHotEncoder + StandardScaler + Ridge) and save/load helpers |
| `train.py` | Fit the pipeline on `data/training.csv`, save to `model/property_model.pkl` |
| `evaluate.py` | Load model, evaluate on `data/test.csv`, print MAE / MAPE / R2 and per-ZIP breakdown |
| `predict.py` | Load model, run inference on `data/demo.csv`, print predicted prices |
| `monitor.py` | Feature drift (KS test + PSI) and prediction drift report |

### Container files

| File | Purpose |
|---|---|
| `Dockerfile` | Single-stage image based on `python:3.12-slim`; default CMD runs the full pipeline |
| `docker-compose.yml` | Individual services for `train`, `evaluate`, `predict`, `monitor`, and `pipeline` (full run) |
| `requirements.txt` | numpy, pandas, scikit-learn, scipy, joblib |

---

## Pipeline run results (2026-04-05)

### Training (in-sample)
```
MAE : $206,220
R2  : 0.8873
```

### Test set evaluation
```
MAE  : $213,029
MAPE : 35.58%
R2   : 0.8820
```

High MAPE is expected — the wide price range across ZIP codes (50k-2M+)
makes percentage errors look large for low-value properties.

### Demo predictions (sample)
```
10001  850 sqft  2015  -> $1,746,757
90210 3200 sqft  1985  -> $2,274,594
77001 2200 sqft  2000  ->   $325,183
```

### Drift report (training vs test)
- `square_footage`: PSI = 0.154 (WARN) — slight over-representation of larger homes in test
- `year_built`: PSI = 0.063 (OK)
- Prediction drift: PSI = 0.103 (WARN) — consistent with feature drift

---

## Design decisions

- **Ridge regression** chosen over a tree model for demo clarity: coefficients
  are interpretable and the linear assumption is reasonable given the synthetic
  data formula.
- **OneHotEncoder with `handle_unknown="ignore"`** so the model gracefully
  handles ZIP codes not seen during training without crashing.
- **PSI thresholds** follow the industry-standard 0.10 / 0.20 split.
- **`model/` directory** is `.gitignore`-able and volume-mounted in Docker
  so trained artefacts persist across container runs.
