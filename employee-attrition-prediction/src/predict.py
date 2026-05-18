"""Load trained model and run predictions."""

from pathlib import Path

import joblib
import pandas as pd

from preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, DROP_COLUMNS, TARGET

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_model(path: Path | str | None = None):
    model_path = Path(path or MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run: python src/train_model.py"
        )
    return joblib.load(model_path)


def predict_attrition(employee: dict | pd.Series, model=None) -> dict:
    pipeline = model or load_model()
    row = pd.DataFrame([employee])
    row = row.drop(columns=[c for c in DROP_COLUMNS + [TARGET] if c in row.columns], errors="ignore")

    proba = float(pipeline.predict_proba(row)[0, 1])
    label = int(pipeline.predict(row)[0])

    return {
        "will_leave": bool(label),
        "attrition_probability": round(proba, 4),
        "retention_probability": round(1 - proba, 4),
        "risk_level": "High" if proba >= 0.5 else "Low",
    }


def predict_batch(df: pd.DataFrame, model=None) -> pd.DataFrame:
    pipeline = model or load_model()
    features = df.drop(columns=[c for c in DROP_COLUMNS + [TARGET] if c in df.columns], errors="ignore")
    proba = pipeline.predict_proba(features)[:, 1]
    pred = pipeline.predict(features)

    return pd.DataFrame(
        {
            "attrition_probability": proba,
            "will_leave": pred.astype(bool),
            "risk_level": ["High" if p >= 0.5 else "Low" for p in proba],
        }
    )
