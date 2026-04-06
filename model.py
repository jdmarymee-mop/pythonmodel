"""Property value regression model definition and persistence helpers."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = "model/property_model.pkl"
FEATURES = ["zip_code", "square_footage", "year_built"]
TARGET = "price"


def build_pipeline() -> Pipeline:
    """Return an untrained sklearn Pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("zip", OneHotEncoder(handle_unknown="ignore"), ["zip_code"]),
            ("num", StandardScaler(), ["square_footage", "year_built"]),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )


def save_model(pipeline: Pipeline, path: str = MODEL_PATH) -> None:
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipeline, path)


def load_model(path: str = MODEL_PATH) -> Pipeline:
    return joblib.load(path)


def predict(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Return price predictions for a DataFrame with FEATURES columns."""
    return pipeline.predict(df[FEATURES])
