"""
Model 1: Demand Forecasting
Predicts future sales of a product given contextual features.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/inventory_data.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "demand_model.pkl")


def load_and_prepare(path=DATA_PATH):
    df = pd.read_csv(path)

    le_day     = LabelEncoder()
    le_weather = LabelEncoder()
    le_cat     = LabelEncoder()
    le_prod    = LabelEncoder()

    df["day_enc"]      = le_day.fit_transform(df["day"])
    df["weather_enc"]  = le_weather.fit_transform(df["weather"])
    df["category_enc"] = le_cat.fit_transform(df["category"])
    df["product_enc"]  = le_prod.fit_transform(df["product_name"])

    features = [
        "day_enc", "month", "is_weekend", "is_holiday",
        "weather_enc", "category_enc", "product_enc",
        "avg_daily_sales", "shelf_life_days", "base_price",
    ]
    target = "actual_sales"

    encoders = {
        "day": le_day,
        "weather": le_weather,
        "category": le_cat,
        "product": le_prod,
    }
    return df, features, target, encoders


def train(path=DATA_PATH):
    df, features, target, encoders = load_and_prepare(path)

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    print(f"[Demand Model] MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}")

    payload = {"model": model, "encoders": encoders, "features": features}
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(payload, f)
    print(f"[Demand Model] Saved → {MODEL_PATH}")
    return payload


def predict(product_name, category, day, month, is_weekend, is_holiday,
            weather, avg_daily_sales, shelf_life_days, base_price):
    if not os.path.exists(MODEL_PATH):
        train()

    with open(MODEL_PATH, "rb") as f:
        payload = pickle.load(f)

    model    = payload["model"]
    encoders = payload["encoders"]
    features = payload["features"]

    def safe_encode(encoder, val):
        classes = list(encoder.classes_)
        return encoder.transform([val])[0] if val in classes else 0

    row = {
        "day_enc":      safe_encode(encoders["day"],      day),
        "month":        month,
        "is_weekend":   int(is_weekend),
        "is_holiday":   int(is_holiday),
        "weather_enc":  safe_encode(encoders["weather"],  weather),
        "category_enc": safe_encode(encoders["category"], category),
        "product_enc":  safe_encode(encoders["product"],  product_name),
        "avg_daily_sales":  avg_daily_sales,
        "shelf_life_days":  shelf_life_days,
        "base_price":       base_price,
    }
    X = pd.DataFrame([row])[features]
    return int(model.predict(X)[0])


if __name__ == "__main__":
    train()
    result = predict("Milk (1L)", "Dairy", "Monday", 6, 0, 0, "Hot", 80, 5, 60)
    print(f"Predicted sales for Milk on Monday (Hot): {result} units")
