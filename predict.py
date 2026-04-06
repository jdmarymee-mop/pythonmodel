"""Run predictions on demo.csv and print results."""
import pandas as pd

from model import FEATURES, load_model, predict

DEMO_CSV = "data/demo.csv"


def main() -> None:
    print("Loading model...")
    pipeline = load_model()

    print(f"Loading demo data from {DEMO_CSV}...")
    df = pd.read_csv(DEMO_CSV)
    df["zip_code"] = df["zip_code"].astype(str)

    preds = predict(pipeline, df)

    df = df.copy()
    df["predicted_price"] = [f"${p:,.0f}" for p in preds]

    print("\n=== Demo Predictions ===")
    print(df[["zip_code", "square_footage", "year_built", "predicted_price"]].to_string(index=False))


if __name__ == "__main__":
    main()
