"""Predict a laptop price with the trained model. Run train_model.py first."""
import argparse

import joblib
import pandas as pd


def main():
    p = argparse.ArgumentParser(description="Predict laptop price")
    p.add_argument("--brand", default="Lenovo")
    p.add_argument("--processor", default="i5")
    p.add_argument("--gpu", default="Integrated")
    p.add_argument("--os", default="Windows")
    p.add_argument("--ram-gb", type=int, default=16)
    p.add_argument("--storage-gb", type=int, default=512)
    p.add_argument("--screen-inches", type=float, default=15.6)
    p.add_argument("--weight-kg", type=float, default=1.8)
    p.add_argument("--battery-wh", type=int, default=56)
    p.add_argument("--model", default="models/laptop_price_model.joblib")
    args = p.parse_args()
    model = joblib.load(args.model)
    row = pd.DataFrame([{
        "brand": args.brand, "processor": args.processor, "gpu": args.gpu,
        "os": args.os, "ram_gb": args.ram_gb, "storage_gb": args.storage_gb,
        "screen_inches": args.screen_inches, "weight_kg": args.weight_kg,
        "battery_wh": args.battery_wh,
    }])
    print(f"Predicted price: INR {model.predict(row)[0]:,.0f}")


if __name__ == "__main__":
    main()
