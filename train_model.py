"""Laptop Price Prediction - training pipeline.

Trains and compares regression models that predict laptop price from
specifications. If data/laptop_data.csv is present it is used; otherwise a
clearly-labelled synthetic demo dataset is generated so the pipeline runs
end-to-end out of the box. Replace the demo data with a real catalogue
CSV (same columns) for production use.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["brand", "processor", "gpu", "os"]
NUMERICAL = ["ram_gb", "storage_gb", "screen_inches", "weight_kg", "battery_wh"]
TARGET = "price_inr"


def make_demo_data(n=1200, seed=42):
    rng = np.random.default_rng(seed)
    brands = ["HP", "Dell", "Lenovo", "Asus", "Acer", "Apple", "MSI"]
    cpus = ["i3", "i5", "i7", "Ryzen5", "Ryzen7", "M2"]
    gpus = ["Integrated", "GTX1650", "RTX3050", "RTX4060"]
    df = pd.DataFrame({
        "brand": rng.choice(brands, n),
        "processor": rng.choice(cpus, n),
        "gpu": rng.choice(gpus, n),
        "os": rng.choice(["Windows", "macOS", "Linux"], n),
        "ram_gb": rng.choice([8, 16, 32], n),
        "storage_gb": rng.choice([256, 512, 1024, 2048], n),
        "screen_inches": rng.choice([13.3, 14.0, 15.6, 16.0, 17.3], n),
        "weight_kg": np.round(rng.uniform(1.1, 2.8, n), 2),
        "battery_wh": rng.choice([42, 56, 70, 86, 99], n),
    })
    cpu_value = df["processor"].map({"i3": 0, "i5": 12000, "i7": 24000, "Ryzen5": 13000, "Ryzen7": 23000, "M2": 30000})
    gpu_value = df["gpu"].map({"Integrated": 0, "GTX1650": 12000, "RTX3050": 22000, "RTX4060": 38000})
    brand_value = df["brand"].map({"Apple": 25000, "MSI": 15000}).fillna(5000)
    df[TARGET] = (28000 + cpu_value + gpu_value + brand_value + df["ram_gb"] * 900 + df["storage_gb"] * 18 + df["battery_wh"] * 120 + rng.normal(0, 4500, n)).round(0)
    return df


def load_data(path):
    if path and Path(path).exists():
        print(f"Loading real dataset: {path}")
        return pd.read_csv(path)
    print("No CSV found - using synthetic demo data (see README).")
    return make_demo_data()


def build_pipeline(model):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERICAL),
    ])
    return Pipeline([("preprocess", pre), ("model", model)])


def main():
    parser = argparse.ArgumentParser(description="Train laptop price model")
    parser.add_argument("--data", default="data/laptop_data.csv")
    parser.add_argument("--out", default="models/laptop_price_model.joblib")
    args = parser.parse_args()
    df = load_data(args.data).dropna(subset=[TARGET])
    X, y = df[CATEGORICAL + NUMERICAL], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    candidates = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }
    best_name, best_pipe, best_r2 = None, None, -np.inf
    for name, model in candidates.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        print(f"{name:18s} MAE={mean_absolute_error(y_test, pred):10.0f}  RMSE={mean_squared_error(y_test, pred) ** 0.5:10.0f}  R2={r2_score(y_test, pred):.4f}")
        if r2_score(y_test, pred) > best_r2:
            best_name, best_pipe, best_r2 = name, pipe, r2_score(y_test, pred)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, out)
    print(f"Best model: {best_name} (R2={best_r2:.4f}) saved to {out}")


if __name__ == "__main__":
    main()
