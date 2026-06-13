"""
Model 3: Bundle Recommendation + Discount Optimizer
"""
import os

BUNDLE_MAP = {
    "Milk (1L)":      ["Bread", "Biscuits"],
    "Bread":          ["Butter", "Eggs (12pk)"],
    "Butter":         ["Bread", "Biscuits"],
    "Eggs (12pk)":    ["Bread", "Butter"],
    "Yogurt":         ["Bananas", "Strawberries"],
    "Bananas":        ["Yogurt", "Strawberries"],
    "Strawberries":   ["Yogurt", "Bananas"],
    "Tomatoes":       ["Cucumber", "Chicken Breast"],
    "Chicken Breast": ["Tomatoes", "Spinach"],
    "Spinach":        ["Tomatoes", "Cucumber"],
    "Cucumber":       ["Tomatoes", "Spinach"],
    "Orange Juice":   ["Bread", "Eggs (12pk)"],
    "Paneer":         ["Tomatoes", "Spinach"],
    "Chips (Lays)":   ["Biscuits"],
    "Biscuits":       ["Milk (1L)"],
}
CATEGORY_BUNDLES = {
    "Dairy":["Bread","Biscuits"],"Bakery":["Butter","Eggs (12pk)"],
    "Fruits":["Yogurt"],"Vegetables":["Chicken Breast","Paneer"],
    "Meat":["Spinach","Tomatoes"],"Beverages":["Bread"],"Snacks":["Milk (1L)"],"Poultry":["Bread","Butter"],
}

def get_bundles(product_name, category):
    return (BUNDLE_MAP.get(product_name, CATEGORY_BUNDLES.get(category, [])))[:2]

def get_discount(risk_label, risk_score, remaining_shelf_life):
    if risk_label == "High":
        return 30 if (remaining_shelf_life <= 1 or risk_score > 0.85) else (25 if risk_score > 0.70 else 20)
    elif risk_label == "Medium":
        return 15 if risk_score > 0.50 else 10
    return 0

def get_recommendation(product_name, category, risk_label, risk_score,
                        remaining_shelf_life, days_to_stockout, current_stock, base_price):
    discount_pct     = get_discount(risk_label, risk_score, remaining_shelf_life)
    bundle           = get_bundles(product_name, category)
    discounted_price = round(base_price * (1 - discount_pct / 100), 2)
    demand_lift_pct  = 1.5 * discount_pct / 100

    if risk_label == "High":   waste_r = min(0.85, 0.60 * (1 + demand_lift_pct))
    elif risk_label == "Medium": waste_r = min(0.60, 0.30 * (1 + demand_lift_pct))
    else:                        waste_r = 0.05

    if discount_pct > 0 and bundle: action = f"Apply {discount_pct}% discount + Bundle with {' & '.join(bundle)}"
    elif discount_pct > 0:          action = f"Apply {discount_pct}% discount immediately"
    elif bundle:                    action = f"Suggest bundle with {' & '.join(bundle)}"
    else:                           action = "No action needed"

    return {
        "discount_pct": discount_pct,
        "discounted_price": discounted_price,
        "bundle_suggestions": bundle,
        "action": action,
        "expected_waste_reduction_pct": round(waste_r * 100, 1),
        "demand_lift_pct": round(demand_lift_pct * 100, 1),
    }

if __name__ == "__main__":
    r = get_recommendation("Milk (1L)","Dairy","High",0.87,1,2.5,200,60)
    for k,v in r.items(): print(f"  {k}: {v}")
