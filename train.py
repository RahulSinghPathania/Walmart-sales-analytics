"""Train the Walmart weekly sales model.

Usage:  python train.py
Input:  Walmart_Sales.csv (same folder)
Output: walmart_model.joblib (used by app.py)
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

CSV = "Walmart_Sales.csv"
FEATURES = ["Store", "Holiday_Flag", "Temperature", "Fuel_Price", "CPI", "Unemployment", "Month", "Week"]


def prepare(df):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    return df


def new_model():
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)


df = prepare(pd.read_csv(CSV, encoding="utf-8-sig"))

# Honest test: train on 2010-2011, test on 2012 data the model has not seen
train = df[df["Date"] < "2012-01-01"]
test = df[df["Date"] >= "2012-01-01"]
model = new_model().fit(train[FEATURES], train["Weekly_Sales"])
pred = model.predict(test[FEATURES])
mape = np.mean(np.abs((test["Weekly_Sales"] - pred) / test["Weekly_Sales"])) * 100

print(f"Test period 2012 ({len(test)} rows)")
print(f"  R2:   {r2_score(test['Weekly_Sales'], pred):.3f}")
print(f"  MAE:  ${mean_absolute_error(test['Weekly_Sales'], pred):,.0f}")
print(f"  MAPE: {mape:.1f}%")

# Final model: retrain on all data for forecasts
final = new_model().fit(df[FEATURES], df["Weekly_Sales"])
joblib.dump({"model": final, "features": FEATURES, "mape": round(mape, 1)},
            "walmart_model.joblib", compress=3)
print("Saved walmart_model.joblib")
