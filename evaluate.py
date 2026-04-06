"""Evaluate the trained model on test.csv and print metrics."""
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score

from model import TARGET, FEATURES, load_model, predict

TEST_CSV = "data/test.csv"


def main() -> None:
    print("Loading model and test data...")
    pipeline = load_model()
    df = pd.read_csv(TEST_CSV)
    df["zip_code"] = df["zip_code"].astype(str)

    y_true = df[TARGET].values
    y_pred = predict(pipeline, df)

    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    r2 = r2_score(y_true, y_pred)

    print("\n=== Test Set Evaluation ===")
    print(f"  Samples : {len(df)}")
    print(f"  MAE     : ${mae:,.0f}")
    print(f"  MAPE    : {mape:.2f}%")
    print(f"  R2      : {r2:.4f}")

    # Per-zip breakdown
    df = df.copy()
    df["predicted"] = y_pred
    df["error"] = df["predicted"] - df[TARGET]
    print("\nPer-ZIP median absolute error:")
    grp = (
        df.groupby("zip_code")
        .apply(lambda g: pd.Series({"samples": len(g), "median_abs_error": g["error"].abs().median()}))
        .reset_index()
    )
    for _, row in grp.iterrows():
        print(f"  {row['zip_code']}  n={int(row['samples'])}  MAE=${row['median_abs_error']:,.0f}")


if __name__ == "__main__":
    main()
