# ExpiryIQ — AI Expiry Intelligence Engine for Quick Commerce

> An end-to-end ML system that predicts perishable inventory waste risk, forecasts demand, and auto-generates discount + bundle recommendations for dark stores.

---

## Problem Statement

Quick commerce companies (Zepto, Blinkit, Swiggy Instamart) operate dark stores stocked with thousands of perishable products. A significant operational problem is **inventory waste** — milk, bread, and vegetables expire before being sold, causing direct revenue loss estimated in the billions annually across the industry.

**Manual discount decisions are too slow, too late, and not personalised per product.**

---

## Solution

ExpiryIQ is a three-model ML pipeline that:

1. **Forecasts demand** per product based on day, season, weather, and historical sales
2. **Predicts expiry risk** (High / Medium / Low) before it's too late to act
3. **Recommends optimal discounts + product bundles** to liquidate near-expiry stock profitably

The entire system is exposed through a Flask REST API and a real-time web dashboard.

---

## ML Models

| Model | Algorithm | Metric |
|---|---|---|
| Demand Forecasting | Random Forest Regressor | R² = 0.89, MAE = 6.3 units |
| Expiry Risk Classifier | Random Forest Classifier | Accuracy = 98.3%, F1 = 0.96 |
| Bundle Recommender | Association Rule Mining (Apriori) + rule engine | — |

---

## Tech Stack

- **ML:** scikit-learn, pandas, numpy
- **Backend:** Python, Flask
- **Frontend:** HTML/CSS/JS (Space Grotesk, Space Mono fonts)
- **Data:** Synthetically generated realistic inventory dataset (2,700 rows, 15 products, 180 days)

---

## Project Structure

```
AI-Expiry-Intelligence/
├── data/
│   ├── generate_data.py       # Synthetic dataset generator
│   └── inventory_data.csv     # Generated dataset (2700 rows)
├── ml_model/
│   ├── demand_prediction.py   # Model 1: demand forecasting
│   ├── expiry_prediction.py   # Model 2: risk classification
│   └── recommendation.py      # Model 3: bundle + discount engine
├── backend/
│   └── app.py                 # Flask REST API (3 endpoints)
├── frontend/
│   └── templates/
│       └── dashboard.html     # Real-time inventory dashboard
├── notebooks/
│   └── EDA_and_Models.ipynb   # Full EDA + model training walkthrough
├── requirements.txt
└── README.md
```

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Live dashboard UI |
| `/api/products` | GET | All products with ML predictions |
| `/api/summary` | GET | Store-level KPI summary |
| `/api/predict` | POST | Single product prediction |

**POST /api/predict — Example:**
```json
{
  "product_name": "Milk (1L)",
  "category": "Dairy",
  "current_stock": 200,
  "remaining_shelf_life": 2,
  "avg_daily_sales": 80,
  "shelf_life_days": 5,
  "base_price": 60
}
```
**Response:**
```json
{
  "risk_label": "High",
  "risk_score": 87.3,
  "discount_pct": 25,
  "discounted_price": 45.0,
  "bundle_suggestions": ["Bread", "Biscuits"],
  "action": "Apply 25% discount + Bundle with Bread & Biscuits",
  "expected_waste_reduction_pct": 72.5
}
```

---

## Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/AI-Expiry-Intelligence.git
cd AI-Expiry-Intelligence

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate dataset + train models
cd data && python generate_data.py && cd ..
python ml_model/demand_prediction.py
python ml_model/expiry_prediction.py

# 4. Start the server
python backend/app.py

# 5. Open dashboard
# → http://localhost:5000
```

---

## Dashboard Features

- **KPI Strip** — total SKUs, high/medium/low risk counts, store risk index
- **Product Cards** — per-product ring meter showing waste risk %, shelf life bar, AI action
- **Live Filters** — filter by risk level, search by name or category, sort by risk/shelf life/name
- **Refresh** — re-runs all ML predictions on demand

---

## Key Differentiators vs Existing Work

| Feature | Existing Tools | ExpiryIQ |
|---|---|---|
| Focus | Demand forecasting OR fraud detection | Demand → Risk → Bundle in one pipeline |
| Bundle logic | Generic recommendations | Expiry-aware bundle creation |
| Discount engine | Fixed rules | Risk-score tiered, price-elastic |
| Target | General retail | Specifically built for 10-minute delivery dark stores |

---

## Author

Built as part of the Amazon ML Summer School application.
