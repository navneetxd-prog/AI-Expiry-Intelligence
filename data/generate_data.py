import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

products = [
    {"name": "Milk (1L)", "category": "Dairy", "shelf_life": 5, "avg_daily_sales": 80, "base_price": 60},
    {"name": "Bread", "category": "Bakery", "shelf_life": 4, "avg_daily_sales": 55, "base_price": 40},
    {"name": "Yogurt", "category": "Dairy", "shelf_life": 7, "avg_daily_sales": 40, "base_price": 35},
    {"name": "Butter", "category": "Dairy", "shelf_life": 14, "avg_daily_sales": 25, "base_price": 50},
    {"name": "Eggs (12pk)", "category": "Poultry", "shelf_life": 21, "avg_daily_sales": 60, "base_price": 90},
    {"name": "Bananas", "category": "Fruits", "shelf_life": 4, "avg_daily_sales": 70, "base_price": 30},
    {"name": "Tomatoes", "category": "Vegetables", "shelf_life": 5, "avg_daily_sales": 65, "base_price": 25},
    {"name": "Chicken Breast", "category": "Meat", "shelf_life": 3, "avg_daily_sales": 45, "base_price": 220},
    {"name": "Orange Juice", "category": "Beverages", "shelf_life": 7, "avg_daily_sales": 30, "base_price": 80},
    {"name": "Spinach", "category": "Vegetables", "shelf_life": 4, "avg_daily_sales": 35, "base_price": 30},
    {"name": "Paneer", "category": "Dairy", "shelf_life": 6, "avg_daily_sales": 50, "base_price": 70},
    {"name": "Chips (Lays)", "category": "Snacks", "shelf_life": 90, "avg_daily_sales": 20, "base_price": 20},
    {"name": "Biscuits", "category": "Snacks", "shelf_life": 120, "avg_daily_sales": 30, "base_price": 25},
    {"name": "Cucumber", "category": "Vegetables", "shelf_life": 6, "avg_daily_sales": 40, "base_price": 20},
    {"name": "Strawberries", "category": "Fruits", "shelf_life": 3, "avg_daily_sales": 25, "base_price": 120},
]

days_of_week = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weather_options = ["Hot", "Normal", "Rainy", "Cold"]
holiday_options = [0, 0, 0, 0, 1]  # 20% chance of holiday

records = []
base_date = datetime(2024, 1, 1)

for day_offset in range(180):
    current_date = base_date + timedelta(days=day_offset)
    day_name = days_of_week[current_date.weekday()]
    month = current_date.month
    is_weekend = 1 if current_date.weekday() >= 5 else 0
    is_holiday = random.choice(holiday_options)
    weather = random.choice(weather_options)

    for product in products:
        # Demand varies by day, weather, holiday
        demand_multiplier = 1.0
        if is_weekend:
            demand_multiplier += 0.3
        if is_holiday:
            demand_multiplier += 0.5
        if weather == "Rainy":
            demand_multiplier += 0.2
        if weather == "Hot" and product["category"] in ["Beverages", "Dairy", "Fruits"]:
            demand_multiplier += 0.25
        if month in [4, 5, 6]:  # Summer
            if product["category"] in ["Beverages", "Fruits", "Dairy"]:
                demand_multiplier += 0.15

        actual_sales = int(product["avg_daily_sales"] * demand_multiplier * np.random.uniform(0.8, 1.2))

        # Stock and expiry simulation
        remaining_shelf_life = random.randint(1, product["shelf_life"])
        stock = int(actual_sales * random.uniform(0.5, 3.0))

        # Sales rate based on time pressure
        sales_velocity = actual_sales / product["avg_daily_sales"]

        # Waste risk calculation (ground truth for supervised learning)
        days_to_sell = stock / max(actual_sales, 1)
        waste_ratio = max(0, days_to_sell - remaining_shelf_life) / max(remaining_shelf_life, 1)

        if waste_ratio > 0.5:
            waste_risk_label = "High"
            waste_risk_score = round(min(0.99, 0.6 + waste_ratio * 0.3 + np.random.uniform(0, 0.1)), 2)
        elif waste_ratio > 0.1:
            waste_risk_label = "Medium"
            waste_risk_score = round(min(0.59, 0.3 + waste_ratio * 0.5 + np.random.uniform(0, 0.1)), 2)
        else:
            waste_risk_label = "Low"
            waste_risk_score = round(max(0.01, waste_ratio * 0.3 + np.random.uniform(0, 0.1)), 2)

        # Recommended discount
        if waste_risk_label == "High":
            discount = random.choice([20, 25, 30])
        elif waste_risk_label == "Medium":
            discount = random.choice([10, 15])
        else:
            discount = 0

        records.append({
            "date": current_date.strftime("%Y-%m-%d"),
            "day": day_name,
            "month": month,
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "weather": weather,
            "product_name": product["name"],
            "category": product["category"],
            "shelf_life_days": product["shelf_life"],
            "base_price": product["base_price"],
            "current_stock": stock,
            "remaining_shelf_life": remaining_shelf_life,
            "avg_daily_sales": product["avg_daily_sales"],
            "actual_sales": actual_sales,
            "sales_velocity": round(sales_velocity, 2),
            "days_to_stockout": round(days_to_sell, 2),
            "waste_risk_score": waste_risk_score,
            "waste_risk_label": waste_risk_label,
            "recommended_discount": discount,
        })

df = pd.DataFrame(records)
df.to_csv("inventory_data.csv", index=False)
print(f"Dataset generated: {len(df)} rows, {df.columns.tolist()}")
print(df["waste_risk_label"].value_counts())
