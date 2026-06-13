"""
Model 2: Expiry Risk Prediction
Classifies inventory as Low / Medium / High waste risk.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

DATA_PATH  = os.path.join(os.path.dirname(__file__), "../data/inventory_data.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "expiry_model.pkl")


def load_and_prepare(path=DATA_PATH):
    df = pd.read_csv(path)
    le_day = LabelEncoder(); le_weather = LabelEncoder()
    le_cat = LabelEncoder(); le_prod = LabelEncoder(); le_label = LabelEncoder()

    df["day_enc"]      = le_day.fit_transform(df["day"])
    df["weather_enc"]  = le_weather.fit_transform(df["weather"])
    df["category_enc"] = le_cat.fit_transform(df["category"])
    df["product_enc"]  = le_prod.fit_transform(df["product_name"])
    df["risk_enc"]     = le_label.fit_transform(df["waste_risk_label"])

    features = [
        "current_stock","remaining_shelf_life","avg_daily_sales",
        "sales_velocity","days_to_stockout","shelf_life_days",
        "day_enc","month","is_weekend","is_holiday",
        "weather_enc","category_enc","product_enc","base_price",
    ]
    encoders = {"day":le_day,"weather":le_weather,"category":le_cat,"product":le_prod,"label":le_label}
    return df, features, "risk_enc", encoders


def train(path=DATA_PATH):
    df, features, target, encoders = load_and_prepare(path)
    X = df[features]; y = df[target]
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
    model = RandomForestClassifier(n_estimators=200,max_depth=15,class_weight="balanced",random_state=42,n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"[Expiry Model] Accuracy: {accuracy_score(y_test,y_pred):.4f}")
    print(classification_report(y_test,y_pred,target_names=encoders["label"].classes_))
    payload = {"model":model,"encoders":encoders,"features":features}
    with open(MODEL_PATH,"wb") as f: pickle.dump(payload,f)
    print(f"[Expiry Model] Saved → {MODEL_PATH}")
    return payload


def predict(product_name,category,day,month,is_weekend,is_holiday,weather,
            current_stock,remaining_shelf_life,avg_daily_sales,
            sales_velocity,days_to_stockout,shelf_life_days,base_price):
    if not os.path.exists(MODEL_PATH): train()
    with open(MODEL_PATH,"rb") as f: payload = pickle.load(f)
    model=payload["model"]; encoders=payload["encoders"]; features=payload["features"]

    def safe_encode(enc,val): return enc.transform([val])[0] if val in list(enc.classes_) else 0

    row = {
        "current_stock":current_stock,"remaining_shelf_life":remaining_shelf_life,
        "avg_daily_sales":avg_daily_sales,"sales_velocity":sales_velocity,
        "days_to_stockout":days_to_stockout,"shelf_life_days":shelf_life_days,
        "day_enc":safe_encode(encoders["day"],day),"month":month,
        "is_weekend":int(is_weekend),"is_holiday":int(is_holiday),
        "weather_enc":safe_encode(encoders["weather"],weather),
        "category_enc":safe_encode(encoders["category"],category),
        "product_enc":safe_encode(encoders["product"],product_name),
        "base_price":base_price,
    }
    X = pd.DataFrame([row])[features]
    pred_enc = model.predict(X)[0]
    pred_proba = model.predict_proba(X)[0]
    risk_label = encoders["label"].inverse_transform([pred_enc])[0]
    class_order = list(encoders["label"].classes_)
    risk_score = round(float(pred_proba[class_order.index(risk_label)]),4)
    return {"risk_label":risk_label,"risk_score":risk_score,
            "probabilities":{c:round(float(p),4) for c,p in zip(class_order,pred_proba)}}


if __name__ == "__main__":
    train()
    r = predict("Milk (1L)","Dairy","Monday",6,0,0,"Hot",200,2,80,1.0,2.5,5,60)
    print(f"Expiry Risk: {r}")
