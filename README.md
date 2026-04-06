# Property Value Regressor — Demo Project

A simple scikit-learn regression model that predicts residential property values
from three features: **zip code**, **square footage**, and **year built**.

> This project is for demonstration purposes only. All data is contrived.

---

## Project Structure

```
pythonmodel/
├── data/
│   ├── training.csv   # 250 labelled samples (used to fit the model)
│   ├── test.csv       # 60 labelled samples (held-out evaluation)
│   └── demo.csv       # 10 unlabelled samples (inference demo)
├── model/
│   └── property_model.pkl  # saved pipeline (created by train.py)
├── generate_data.py   # re-generate all CSV files
├── model.py           # pipeline definition + save/load helpers
├── train.py           # fit the model on training.csv
├── evaluate.py        # evaluate on test.csv (MAE, MAPE, R²)
├── predict.py         # run inference on demo.csv
├── monitor.py         # feature- and prediction-drift report
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Quickstart (local)

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Regenerate data

```bash
python generate_data.py
```

### 3. Train

```bash
python train.py
```

Saves the fitted pipeline to `model/property_model.pkl`.

### 4. Evaluate on test set

```bash
python evaluate.py
```

Prints MAE, MAPE, R² and a per-ZIP breakdown.

### 5. Predict on demo data

```bash
python predict.py
```

Runs inference on `data/demo.csv` and prints predicted prices.

### 6. Monitor drift

```bash
# Compare training distribution vs test distribution
python monitor.py

# Compare training distribution vs a custom CSV
python monitor.py --current data/demo.csv
```

Prints a drift report with KS-test statistics, Population Stability Index (PSI),
and a prediction-drift section.

---

## Quickstart (Docker)

### Build the image

```bash
docker build -t property-model .
```

### Run the full pipeline (train → evaluate → predict → monitor)

```bash
docker run --rm -v "$(pwd)/model:/app/model" property-model
```

### Run individual steps via docker-compose

```bash
# Train only
docker compose run --rm train

# Evaluate only (model must exist)
docker compose run --rm evaluate

# Predict on demo data
docker compose run --rm predict

# Drift monitor
docker compose run --rm monitor

# Full pipeline
docker compose run --rm pipeline
```

The `model/` directory is mounted as a volume so the trained model persists
between container runs.

---

## Model Details

| Item | Value |
|---|---|
| Algorithm | Ridge regression (α = 1.0) |
| Preprocessor | OneHotEncoder (zip_code) + StandardScaler (numeric) |
| Framework | scikit-learn Pipeline |

### Features

| Feature | Type | Description |
|---|---|---|
| `zip_code` | Categorical | 5-digit US ZIP code |
| `square_footage` | Numeric | Total living area in sq ft |
| `year_built` | Numeric | Year the property was constructed |

### Target

`price` — estimated property sale price in USD.

---

## Drift Monitoring

`monitor.py` computes two drift metrics for numeric features:

- **KS statistic** — Kolmogorov-Smirnov two-sample test (p-value included)
- **PSI** — Population Stability Index

PSI thresholds used:

| PSI | Status |
|---|---|
| < 0.10 | OK |
| 0.10 – 0.20 | WARN |
| ≥ 0.20 | ALERT |

Categorical (`zip_code`) drift is shown as a percentage-point shift per category.
Prediction drift is also reported when the model is available.
