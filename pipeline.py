"""MotorLens pipeline: load -> clean -> feature engineering -> XGBoost -> evaluate -> save.

Works with the Craigslist used-cars dataset (austinreese/craigslist-carstrucks-data,
saved as data/cars.csv) or any CSV with columns:
    make, model, year, mileage, price, fuel_type, transmission
Craigslist column names (manufacturer, odometer, fuel) are mapped automatically.

Run:  python pipeline.py
Outputs:
    data/cars_clean.csv       cleaned dataset
    models/price_model.pkl    dict with model + encoders + metadata (joblib)
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "cars.csv"
CLEAN = ROOT / "data" / "cars_clean.csv"
MODEL_PATH = ROOT / "models" / "price_model.pkl"

CURRENT_YEAR = 2026
COLUMN_ALIASES = {"manufacturer": "make", "odometer": "mileage", "fuel": "fuel_type"}
REQUIRED = ["make", "model", "year", "mileage", "price", "fuel_type", "transmission"]
MILEAGE_BINS = [0, 25_000, 60_000, 100_000, 150_000, np.inf]
MILEAGE_LABELS = ["0-25k", "25-60k", "60-100k", "100-150k", "150k+"]


def load_and_clean(path: Path = RAW) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df[[c for c in df.columns if c in REQUIRED + ["posting_date"]]].copy()

    # type casting
    for col in ["year", "mileage", "price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["make", "model", "fuel_type", "transmission"]:
        df[col] = df[col].astype("string").str.strip().str.lower()

    # nulls in essential fields
    df = df.dropna(subset=REQUIRED)

    # outliers / junk (craigslist has $0 listings and joke prices)
    df = df[df["price"].between(1_000, 150_000)]
    df = df[df["year"].between(1990, CURRENT_YEAR)]
    df = df[df["mileage"].between(0, 400_000)]

    df = df.drop_duplicates()
    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["car_age"] = CURRENT_YEAR - out["year"]
    out["mileage_bucket"] = pd.cut(out["mileage"], bins=MILEAGE_BINS, labels=MILEAGE_LABELS)
    out["miles_per_year"] = out["mileage"] / out["car_age"].clip(lower=1)
    return out


def fit_brand_encoding(train: pd.DataFrame) -> dict:
    """Target (mean-price) encoding for make and model, fit on training data only."""
    global_mean = float(train["price"].mean())
    enc = {"global_mean": global_mean}
    for col in ["make", "model"]:
        # smoothed target encoding to keep rare categories sane
        stats = train.groupby(col)["price"].agg(["mean", "count"])
        smooth = 20
        stats["enc"] = (stats["mean"] * stats["count"] + global_mean * smooth) / (stats["count"] + smooth)
        enc[col] = stats["enc"].to_dict()
    return enc


def apply_encoding(df: pd.DataFrame, enc: dict) -> pd.DataFrame:
    out = df.copy()
    for col in ["make", "model"]:
        out[f"{col}_enc"] = out[col].map(enc[col]).fillna(enc["global_mean"])
    out = pd.get_dummies(out, columns=["fuel_type", "transmission", "mileage_bucket"], dtype=float)
    return out


FEATURE_BASE = ["car_age", "mileage", "miles_per_year", "make_enc", "model_enc"]


def build_matrix(df: pd.DataFrame, feature_cols: list[str] | None = None):
    dummy_cols = [c for c in df.columns if c.startswith(("fuel_type_", "transmission_", "mileage_bucket_"))]
    cols = feature_cols if feature_cols is not None else FEATURE_BASE + sorted(dummy_cols)
    X = df.reindex(columns=cols, fill_value=0.0)
    return X, cols


def main():
    print(f"Loading {RAW} ...")
    df = load_and_clean()
    print(f"Clean rows: {len(df):,}")

    df = engineer_features(df)
    CLEAN.parent.mkdir(exist_ok=True)
    df.to_csv(CLEAN, index=False)
    print(f"Saved cleaned dataset -> {CLEAN}")

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    enc = fit_brand_encoding(train_df)
    train_enc = apply_encoding(train_df, enc)
    test_enc = apply_encoding(test_df, enc)

    X_train, feature_cols = build_matrix(train_enc)
    X_test, _ = build_matrix(test_enc, feature_cols)
    y_train, y_test = train_df["price"], test_df["price"]

    model = XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))
    print(f"\nTest RMSE: ${rmse:,.0f}")
    print(f"Test R^2:  {r2:.3f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    bundle = {
        "model": model,
        "encoding": enc,
        "feature_cols": feature_cols,
        "mileage_bins": MILEAGE_BINS,
        "mileage_labels": MILEAGE_LABELS,
        "current_year": CURRENT_YEAR,
        "metrics": {"rmse": rmse, "r2": r2},
        "makes": sorted(df["make"].unique().tolist()),
        "models_by_make": df.groupby("make")["model"].unique().apply(sorted).apply(list).to_dict(),
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"Saved model bundle -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
