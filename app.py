"""Walmart Sales Analytics - Streamlit app.

Run:  streamlit run app.py
Needs: Walmart_Sales.csv and walmart_model.joblib in the same folder.
"""
import calendar
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Walmart Sales Analytics", page_icon="🛒", layout="wide")

ACCENT, GOLD, GREEN = "#3b82f6", "#f59e0b", "#10b981"
REQUIRED = ["Store", "Date", "Weekly_Sales", "Holiday_Flag", "Temperature", "Fuel_Price", "CPI", "Unemployment"]
FEATURES = ["Store", "Holiday_Flag", "Temperature", "Fuel_Price", "CPI", "Unemployment", "Month", "Week"]
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "walmart_model.joblib"


st.markdown("""
<style>
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(14px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes pulseGlow {
  0%, 100% { box-shadow: 0 0 0 rgba(59,130,246,0); }
  50% { box-shadow: 0 0 18px rgba(59,130,246,.28); }
}
[data-testid="stAppViewContainer"] { background: radial-gradient(circle at top right, #172554 0%, #0b1120 42%, #080c16 100%); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, rgba(15,23,42,.98), rgba(8,12,22,.98)); border-right: 1px solid rgba(148,163,184,.12); }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color: #dbeafe; }
[data-testid="stMetric"] { background: linear-gradient(145deg, rgba(30,41,59,.92), rgba(15,23,42,.92)); border: 1px solid rgba(148,163,184,.14); border-radius: 16px; padding: 16px; animation: fadeUp .55s ease-out both; }
[data-testid="stMetricLabel"] { color: #94a3b8 !important; }
[data-testid="stMetricValue"] { color: #f8fafc !important; }
[data-testid="stPlotlyChart"] { border: 1px solid rgba(148,163,184,.10); border-radius: 16px; background: rgba(15,23,42,.62); padding: 8px; animation: fadeUp .65s ease-out both; }
[data-testid="stDataFrame"] { border: 1px solid rgba(148,163,184,.12); border-radius: 12px; overflow: hidden; }
.stButton > button { border-radius: 12px; border: 1px solid rgba(96,165,250,.55); background: linear-gradient(135deg, #2563eb, #3b82f6); color: white; min-height: 44px; font-weight: 700; transition: all .22s ease; }
.stButton > button:hover { transform: translateY(-2px); border-color: #93c5fd; animation: pulseGlow 1.4s ease-in-out infinite; }
[data-testid="stRadio"] { background: rgba(30,41,59,.45); border-radius: 12px; padding: 8px; }
[data-testid="stTitle"] { color: #f8fafc; letter-spacing: -.02em; }
hr { border-color: rgba(148,163,184,.12); }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Find the first CSV in this folder that has the Walmart columns."""
    for path in sorted(BASE_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
            continue
        df.columns = df.columns.str.strip()
        if all(c in df.columns for c in REQUIRED):
            df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")
            df = df.dropna(subset=["Date"])
            if not df.empty:
                return df, path.name
    return None, None


def rebuild_forecast_model():
    """Train a fresh model when the saved joblib is incompatible with this runtime."""
    data, _ = load_data()
    if data is None:
        raise ValueError("A valid Walmart sales CSV is required to rebuild the forecast model.")

    data = data.copy()
    data["Month"] = data["Date"].dt.month
    data["Week"] = data["Date"].dt.isocalendar().week.astype(int)
    train = data[data["Date"] < "2012-01-01"]
    test = data[data["Date"] >= "2012-01-01"]
    params = {"n_estimators": 200, "min_samples_leaf": 3, "random_state": 42, "n_jobs": -1}

    if train.empty or test.empty:
        raise ValueError("The dataset must include records before and during 2012 to calculate forecast accuracy.")

    validation_model = RandomForestRegressor(**params).fit(train[FEATURES], train["Weekly_Sales"])
    predictions = validation_model.predict(test[FEATURES])
    mape = float(np.mean(np.abs((test["Weekly_Sales"] - predictions) / test["Weekly_Sales"])) * 100)
    model = RandomForestRegressor(**params).fit(data[FEATURES], data["Weekly_Sales"])
    return {"model": model, "features": FEATURES, "mape": round(mape, 1)}


@st.cache_resource
def load_model():
    """Load the saved estimator, or rebuild it if its pickle cannot load here."""
    try:
        if MODEL_PATH.exists():
            bundle = joblib.load(MODEL_PATH)
            if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
                raise ValueError("The saved model bundle has an invalid format.")
            return bundle, None
        return rebuild_forecast_model(), None
    except Exception as saved_model_error:
        try:
            return rebuild_forecast_model(), None
        except Exception as rebuild_error:
            return None, (
                f"Could not load the saved model ({type(saved_model_error).__name__}: {saved_model_error}) "
                f"or rebuild it ({type(rebuild_error).__name__}: {rebuild_error})."
            )


def style(fig, title):
    fig.update_layout(
        title=title, template="plotly_dark", height=340,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


df, data_file = load_data()
if df is None:
    st.error("No Walmart sales CSV found in this folder. Copy Walmart_Sales.csv here and restart the app.")
    st.stop()
st.sidebar.caption(f"Data file: {data_file}")

st.sidebar.header("Navigation")
page = st.sidebar.radio("Page", ["Dashboard", "Forecast"], label_visibility="collapsed")

# ---------- Dashboard ----------
if page == "Dashboard":
    st.sidebar.header("Filters")
    all_stores = sorted(df["Store"].unique())
    stores = st.sidebar.multiselect("Stores", all_stores, default=all_stores)
    dr = st.sidebar.date_input("Date range", value=(df["Date"].min().date(), df["Date"].max().date()))
    start, end = (dr[0], dr[1]) if isinstance(dr, (tuple, list)) and len(dr) == 2 else (df["Date"].min().date(), df["Date"].max().date())

    f = df[df["Store"].isin(stores) & df["Date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    if f.empty:
        st.warning("No data for the selected filters.")
        st.stop()

    hol = f[f["Holiday_Flag"] == 1]["Weekly_Sales"].mean()
    reg = f[f["Holiday_Flag"] == 0]["Weekly_Sales"].mean()
    uplift = f"{(hol / reg - 1) * 100:+.1f}%" if pd.notna(hol) and pd.notna(reg) and reg != 0 else "N/A"

    st.title("Walmart Sales Analytics")
    st.caption(f"{f['Store'].nunique()} stores · {f['Date'].nunique()} weeks · "
               f"{f['Date'].min():%b %Y} to {f['Date'].max():%b %Y}")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Sales", f"${f['Weekly_Sales'].sum() / 1e9:,.2f}B")
    k2.metric("Avg Weekly Sales per Store", f"${f['Weekly_Sales'].mean() / 1e3:,.0f}K")
    k3.metric("Holiday Week Uplift", uplift)
    k4.metric("Stores Selected", f"{f['Store'].nunique()}")

    weekly = f.groupby("Date")["Weekly_Sales"].sum().reset_index()
    holiday_weeks = weekly[weekly["Date"].isin(f[f["Holiday_Flag"] == 1]["Date"])]
    fig = px.line(weekly, x="Date", y="Weekly_Sales")
    fig.update_traces(line_color=ACCENT)
    fig.add_scatter(x=holiday_weeks["Date"], y=holiday_weeks["Weekly_Sales"], mode="markers",
                    name="Holiday week", marker=dict(color=GOLD, size=9))
    st.plotly_chart(style(fig, "Total Weekly Sales (holiday weeks marked)"), use_container_width=True)

    c1, c2 = st.columns(2)
    top = f.groupby("Store")["Weekly_Sales"].mean().nlargest(10).reset_index()
    top["Store"] = top["Store"].astype(str)
    fig = px.bar(top, x="Weekly_Sales", y="Store", orientation="h")
    fig.update_traces(marker_color=ACCENT).update_yaxes(categoryorder="total ascending")
    c1.plotly_chart(style(fig, "Top 10 Stores by Avg Weekly Sales"), use_container_width=True)

    monthly = f.assign(M=f["Date"].dt.month).groupby("M")["Weekly_Sales"].mean().reset_index()
    monthly["Month"] = monthly["M"].map(lambda i: calendar.month_abbr[i])
    fig = px.bar(monthly, x="Month", y="Weekly_Sales")
    fig.update_traces(marker_color=GREEN)
    c2.plotly_chart(style(fig, "Avg Weekly Sales by Month"), use_container_width=True)

    c3, c4 = st.columns(2)
    holiday_df = pd.DataFrame({"Type": ["Holiday week", "Regular week"], "Avg Sales": [hol, reg]})
    fig = px.bar(holiday_df, x="Type", y="Avg Sales", color="Type", color_discrete_sequence=[GOLD, ACCENT])
    c3.plotly_chart(style(fig, "Holiday vs Regular Weeks"), use_container_width=True)

    cols = ["Weekly_Sales", "Temperature", "Fuel_Price", "CPI", "Unemployment"]
    fig = px.imshow(f[cols].corr().round(2), text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r")
    c4.plotly_chart(style(fig, "Correlation with Weekly Sales"), use_container_width=True)

    with st.expander("View filtered data"):
        st.dataframe(f, use_container_width=True, hide_index=True)

# ---------- Forecast ----------
else:
    st.title("Weekly Sales Forecast")
    bundle, model_error = load_model()
    if model_error:
        st.error(model_error)
        st.stop()
    st.caption(f"Random Forest model · typical error about {bundle['mape']}% on 2012 test data")

    store = int(st.selectbox("Store", sorted(df["Store"].unique())))
    store_df = df[df["Store"] == store]

    a, b = st.columns(2)
    week_date = a.date_input("Week date", value=(df["Date"].max() + pd.Timedelta(days=7)).date())
    holiday = b.checkbox("Holiday week")

    e1, e2, e3, e4 = st.columns(4)
    temp = e1.number_input("Temperature (°F)", value=float(store_df["Temperature"].median()))
    fuel = e2.number_input("Fuel price ($)", value=float(store_df["Fuel_Price"].median()))
    cpi = e3.number_input("CPI", value=float(store_df["CPI"].median()))
    unemp = e4.number_input("Unemployment (%)", value=float(store_df["Unemployment"].median()))

    if st.button("Predict weekly sales", type="primary"):
        ts = pd.Timestamp(week_date)
        X = pd.DataFrame([{
            "Store": store, "Holiday_Flag": int(holiday), "Temperature": temp, "Fuel_Price": fuel,
            "CPI": cpi, "Unemployment": unemp, "Month": ts.month, "Week": int(ts.isocalendar().week),
        }])[bundle["features"]]
        pred = float(bundle["model"].predict(X)[0])
        avg = store_df["Weekly_Sales"].mean()

        m1, m2 = st.columns(2)
        m1.metric("Predicted Weekly Sales", f"${pred:,.0f}")
        m2.metric("Store's Historical Average", f"${avg:,.0f}", f"{(pred / avg - 1) * 100:+.1f}%")

        hist = store_df.sort_values("Date")
        fig = px.line(hist, x="Date", y="Weekly_Sales")
        fig.update_traces(line_color=ACCENT)
        fig.add_scatter(x=[ts], y=[pred], mode="markers", name="Prediction",
                        marker=dict(color=GOLD, size=12))
        st.plotly_chart(style(fig, f"Store {store}: History and Prediction"), use_container_width=True)
        st.caption("Predictions are estimates. Actual sales can differ by the typical error shown above.")
