from flask import Flask, jsonify, request, render_template
import pandas as pd
import numpy as np
import sys, os
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ml_model.demand_prediction import predict as demand_predict
from ml_model.expiry_prediction import predict as expiry_predict
from ml_model.recommendation import get_recommendation

app = Flask(__name__, template_folder="../frontend/templates", static_folder="../frontend/static")
DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/inventory_data.csv")

def get_today_context():
    now = datetime.now()
    days = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    return {"day":days[now.weekday()],"month":now.month,"is_weekend":int(now.weekday()>=5),"is_holiday":0,"weather":"Normal"}

def analyse_product(row, ctx):
    days_to_stockout = row["current_stock"] / max(row["avg_daily_sales"], 1)
    sales_velocity = row["avg_daily_sales"] / max(row["avg_daily_sales"], 1)
    predicted_demand = demand_predict(row["product_name"],row["category"],ctx["day"],ctx["month"],ctx["is_weekend"],ctx["is_holiday"],ctx["weather"],row["avg_daily_sales"],row["shelf_life_days"],row["base_price"])
    expiry = expiry_predict(row["product_name"],row["category"],ctx["day"],ctx["month"],ctx["is_weekend"],ctx["is_holiday"],ctx["weather"],row["current_stock"],row["remaining_shelf_life"],row["avg_daily_sales"],sales_velocity,days_to_stockout,row["shelf_life_days"],row["base_price"])
    rec = get_recommendation(row["product_name"],row["category"],expiry["risk_label"],expiry["risk_score"],row["remaining_shelf_life"],days_to_stockout,row["current_stock"],row["base_price"])
    return {"product_name":row["product_name"],"category":row["category"],"current_stock":int(row["current_stock"]),"remaining_shelf_life":int(row["remaining_shelf_life"]),"base_price":float(row["base_price"]),"avg_daily_sales":float(row["avg_daily_sales"]),"predicted_demand":predicted_demand,"days_to_stockout":round(days_to_stockout,1),"risk_label":expiry["risk_label"],"risk_score":round(expiry["risk_score"]*100,1),"discount_pct":rec["discount_pct"],"discounted_price":rec["discounted_price"],"bundle_suggestions":rec["bundle_suggestions"],"action":rec["action"],"expected_waste_reduction":rec["expected_waste_reduction_pct"],"demand_lift_pct":rec["demand_lift_pct"]}

def load_snapshot():
    df = pd.read_csv(DATA_PATH)
    latest = df.sort_values("date").groupby("product_name").last().reset_index()
    rng = np.random.default_rng(int(datetime.now().strftime("%H%M")))
    latest["current_stock"] = (latest["avg_daily_sales"]*rng.uniform(0.5,3.0,len(latest))).astype(int)
    latest["remaining_shelf_life"] = latest["shelf_life_days"].apply(lambda x: max(1,rng.integers(1,x+1)))
    return latest

@app.route("/")
def index(): return render_template("dashboard.html")

@app.route("/api/products")
def api_products():
    ctx=get_today_context(); latest=load_snapshot()
    results=[analyse_product(row,ctx) for _,row in latest.iterrows()]
    results.sort(key=lambda x:x["risk_score"],reverse=True)
    return jsonify({"status":"ok","context":ctx,"products":results})

@app.route("/api/predict",methods=["POST"])
def api_predict():
    data=request.get_json(force=True); ctx=get_today_context()
    for k in ("day","month","is_weekend","is_holiday","weather"):
        if k in data: ctx[k]=data[k]
    required=["product_name","category","current_stock","remaining_shelf_life","avg_daily_sales","shelf_life_days","base_price"]
    missing=[r for r in required if r not in data]
    if missing: return jsonify({"status":"error","missing_fields":missing}),400
    return jsonify({"status":"ok","result":analyse_product(data,ctx)})

@app.route("/api/summary")
def api_summary():
    ctx=get_today_context(); latest=load_snapshot()
    results=[analyse_product(row,ctx) for _,row in latest.iterrows()]
    total=len(results)
    return jsonify({"status":"ok","summary":{"total_products":total,"high_risk":sum(1 for r in results if r["risk_label"]=="High"),"medium_risk":sum(1 for r in results if r["risk_label"]=="Medium"),"low_risk":sum(1 for r in results if r["risk_label"]=="Low"),"with_discount":sum(1 for r in results if r["discount_pct"]>0),"avg_risk_score":round(sum(r["risk_score"] for r in results)/total,1),"context":ctx}})

if __name__=="__main__": app.run(debug=True,host="0.0.0.0",port=5000)
