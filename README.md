# Laptop Price Prediction

A machine learning regression project that predicts laptop prices from hardware specifications — brand, processor, GPU, RAM, storage, display size, weight and battery — using Python and scikit-learn.

## Highlights
- End-to-end pipeline: preprocessing (one-hot encoding + scaling) inside a scikit-learn `Pipeline`, so training and inference always apply identical transformations
- Model comparison: Ridge Regression vs Random Forest vs Gradient Boosting
- Evaluation with MAE, RMSE and R² on a held-out test set (80/20 split)
- Best model automatically selected and saved with `joblib`
- Command-line prediction script for new laptop configurations

## Tech Stack
Python · pandas · NumPy · scikit-learn · joblib

## Project Structure
```
laptop-price-prediction/
├── train_model.py     # training + model comparison + evaluation
├── predict.py         # CLI to predict price for a configuration
├── requirements.txt
└── data/              # optional: place laptop_data.csv here
```

## How to Run
```bash
pip install -r requirements.txt
python train_model.py
python predict.py --brand Lenovo --processor i5 --ram-gb 16 --storage-gb 512
```

## Dataset
If `data/laptop_data.csv` exists, it is used for training. Expected columns:
`brand, processor, gpu, os, ram_gb, storage_gb, screen_inches, weight_kg, battery_wh, price_inr`.

If no CSV is present, the script generates a clearly-labelled synthetic demo dataset so the full pipeline runs end-to-end out of the box. Replace it with a real catalogue CSV (same columns) for production use — no code changes needed.

## Approach
1. Separate categorical (brand, processor, GPU, OS) and numerical (RAM, storage, screen, weight, battery) features
2. One-hot encode categoricals (unknown categories ignored at inference) and standard-scale numericals
3. Train three regressors, compare MAE / RMSE / R², keep the best by R²
4. Persist the full pipeline for reuse in `predict.py`

## Author
Atharv Vijay Vairal — Final-year BE IT (2027) · Python · SQL · Machine Learning
