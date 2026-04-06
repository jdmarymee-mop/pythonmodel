"""Train the property value regression model on training.csv."""
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from model import TARGET, FEATURES, build_pipeline, save_model

TRAIN_CSV = "data/training.csv"


def main() -> None:
    print("Loading training data...")
    df = pd.read_csv(TRAIN_CSV)
    df["zip_code"] = df["zip_code"].astype(str)

    X = df[FEATURES]
    y = df[TARGET]

    print(f"  {len(df)} samples, features: {FEATURES}")

    pipeline = build_pipeline()
    pipeline.fit(X, y)

    preds = pipeline.predict(X)
    mae = mean_absolute_error(y, preds)
    r2 = r2_score(y, preds)
    print(f"\nTraining metrics (in-sample):")
    print(f"  MAE : ${mae:,.0f}")
    print(f"  R2  : {r2:.4f}")

    save_model(pipeline)
    print("\nModel saved to model/property_model.pkl")


if __name__ == "__main__":
    main()
