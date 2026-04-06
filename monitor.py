"""
Drift monitor for the property value model.

Compares a reference dataset (training.csv) against a current dataset
(test.csv or demo.csv) and reports feature drift and prediction drift.

Usage:
    python monitor.py                          # compare training vs test
    python monitor.py --current data/demo.csv  # compare training vs demo
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

from model import FEATURES, load_model, predict

REFERENCE_CSV = "data/training.csv"
DEFAULT_CURRENT_CSV = "data/test.csv"

NUMERIC_FEATURES = ["square_footage", "year_built"]
CAT_FEATURES = ["zip_code"]

PSI_BINS = 10
PSI_WARN = 0.1   # mild drift
PSI_ALERT = 0.2  # significant drift

SEP1 = "=" * 60
SEP2 = "-" * 60


# ---------------------------------------------------------------------------
# PSI (Population Stability Index)
# ---------------------------------------------------------------------------

def compute_psi(ref: np.ndarray, cur: np.ndarray, bins: int = PSI_BINS) -> float:
    """PSI for a numeric feature."""
    breakpoints = np.percentile(ref, np.linspace(0, 100, bins + 1))
    breakpoints[0] -= 1e-6
    breakpoints[-1] += 1e-6

    ref_pct = np.histogram(ref, bins=breakpoints)[0] / len(ref)
    cur_pct = np.histogram(cur, bins=breakpoints)[0] / len(cur)

    # Avoid division by zero
    ref_pct = np.where(ref_pct == 0, 1e-6, ref_pct)
    cur_pct = np.where(cur_pct == 0, 1e-6, cur_pct)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_label(psi: float) -> str:
    if psi < PSI_WARN:
        return "OK"
    if psi < PSI_ALERT:
        return "WARN"
    return "ALERT"


# ---------------------------------------------------------------------------
# KS test for numeric features
# ---------------------------------------------------------------------------

def ks_test(ref: np.ndarray, cur: np.ndarray):
    result = stats.ks_2samp(ref, cur)
    return result.statistic, result.pvalue


# ---------------------------------------------------------------------------
# Categorical distribution shift
# ---------------------------------------------------------------------------

def cat_drift(ref: pd.Series, cur: pd.Series) -> dict:
    all_cats = set(ref.unique()) | set(cur.unique())
    ref_dist = ref.value_counts(normalize=True)
    cur_dist = cur.value_counts(normalize=True)
    rows = {}
    for c in sorted(all_cats):
        rows[c] = {
            "ref_%": round(ref_dist.get(c, 0) * 100, 1),
            "cur_%": round(cur_dist.get(c, 0) * 100, 1),
        }
    return rows


# ---------------------------------------------------------------------------
# Main report
# ---------------------------------------------------------------------------

def run_report(reference_csv: str, current_csv: str) -> None:
    print()
    print(SEP1)
    print("  PROPERTY MODEL - DRIFT REPORT")
    print(SEP1)
    print(f"  Reference : {reference_csv}")
    print(f"  Current   : {current_csv}")

    ref = pd.read_csv(reference_csv)
    cur = pd.read_csv(current_csv)
    ref["zip_code"] = ref["zip_code"].astype(str)
    cur["zip_code"] = cur["zip_code"].astype(str)

    print(f"\n  Reference samples : {len(ref)}")
    print(f"  Current samples   : {len(cur)}")

    # ---- Numeric feature drift ----
    print()
    print(SEP2)
    print("  NUMERIC FEATURE DRIFT")
    print(SEP2)
    hdr = f"  {'Feature':<20} {'Ref mean':>12} {'Cur mean':>12} {'KS stat':>9} {'p-val':>8} {'PSI':>8} {'Status':>8}"
    print(hdr)
    for feat in NUMERIC_FEATURES:
        r = ref[feat].values.astype(float)
        c = cur[feat].values.astype(float)
        ks_stat, pval = ks_test(r, c)
        psi = compute_psi(r, c)
        label = psi_label(psi)
        print(
            f"  {feat:<20} {r.mean():>12.1f} {c.mean():>12.1f} "
            f"{ks_stat:>9.4f} {pval:>8.4f} {psi:>8.4f} {label:>8}"
        )

    # ---- Categorical feature drift ----
    print()
    print(SEP2)
    print("  CATEGORICAL FEATURE DRIFT  (zip_code)")
    print(SEP2)
    print(f"  {'ZIP':>8}  {'Ref %':>8}  {'Cur %':>8}  {'delta pp':>8}")
    drift = cat_drift(ref["zip_code"], cur["zip_code"])
    for zip_code, d in drift.items():
        delta = d["cur_%"] - d["ref_%"]
        print(f"  {zip_code:>8}  {d['ref_%']:>8.1f}  {d['cur_%']:>8.1f}  {delta:>+8.1f}")

    # ---- Prediction drift (if both sets have FEATURES) ----
    try:
        pipeline = load_model()
        ref_has_features = all(f in ref.columns for f in FEATURES)
        cur_has_features = all(f in cur.columns for f in FEATURES)
        if ref_has_features and cur_has_features:
            ref_preds = predict(pipeline, ref)
            cur_preds = predict(pipeline, cur)
            ks_stat, pval = ks_test(ref_preds, cur_preds)
            psi = compute_psi(ref_preds, cur_preds)
            label = psi_label(psi)
            print()
            print(SEP2)
            print("  PREDICTION DRIFT")
            print(SEP2)
            print(f"  Ref predictions  mean=${ref_preds.mean():>12,.0f}  std=${ref_preds.std():>10,.0f}")
            print(f"  Cur predictions  mean=${cur_preds.mean():>12,.0f}  std=${cur_preds.std():>10,.0f}")
            print(f"  KS stat={ks_stat:.4f}  p-val={pval:.4f}  PSI={psi:.4f}  Status={label}")
    except FileNotFoundError:
        print("\n  [Skipping prediction drift -- model not trained yet]")

    # ---- Summary ----
    print()
    print(SEP1)
    print("  Legend: OK = PSI<0.10  WARN = PSI<0.20  ALERT = PSI>=0.20")
    print(SEP1)
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitor feature and prediction drift.")
    parser.add_argument(
        "--reference", default=REFERENCE_CSV, help="Reference (training) CSV path"
    )
    parser.add_argument(
        "--current", default=DEFAULT_CURRENT_CSV, help="Current data CSV path"
    )
    args = parser.parse_args()
    run_report(args.reference, args.current)
