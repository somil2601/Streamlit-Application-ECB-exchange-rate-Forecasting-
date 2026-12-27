import re
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(page_title="GB Electricity Price Analytics", page_icon="⚡", layout="wide")
st.title("⚡ GB Electricity Price Analytics & Forecasting")
st.caption("Exploratory analysis and next-quarter prediction of Electricity: Small prices.")

TARGET = "Electricity: Small [Note 3]"
REQUESTED_FEATURES = [
    "Gas: median [Note 2, 4]", "Heavy Fuel Oil: Average [Note 3]",
    "Heavy Fuel Oil: Medium [Note 3]", "Coal: Average", "Gas: Medium [Note 4]",
    "Coal: Large", "Heavy Fuel Oil: median [Note 2, 3]",
    "Heavy Fuel Oil: Small [Note 3]", "Gas: Small [Note 4]",
    "Gas Oil: Small [Note 3]", "Gas: Firm [Note 4]", "Year",
    "Gas: Average [Note 4]", "Gas Oil: Average [Note 3]",
    "Gas Oil: Large [Note 3]", "Gas: Large [Note 4]",
    "Gas Oil: Medium [Note 3]", "Gas Oil: median [Note 2, 3]"
]
QUARTER_MAP = {
    "Jan to Mar": 1, "Apr to Jun": 2, "Jul to Sep": 3, "Oct to Dec": 4,
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4,
    "1": 1, "2": 2, "3": 3, "4": 4,
    "1.0": 1, "2.0": 2, "3.0": 3, "4.0": 4
}

def clean_columns(df):
    df = df.copy()
    df.columns = [re.sub(r"\s+", " ", str(c).replace("\n", " ").strip()) for c in df.columns]
    return df

def read_data(file):
    if file.name.lower().endswith((".xlsx", ".xls")):
        raw =  pd.read_excel(file, sheet_name="3.1.2", header = None)
    else:
        raw = pd.read_csv(file, header = None)

    header_idx = None
    for idx, row in raw.head(20).iterrows():
        vals = {str(v).strip() for v in row.dropna()}
        if "Year" in vals and "Quarter" in vals:
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError("Could not find a header row containing 'Year' and 'Quarter'.")

    df = raw.iloc[header_idx + 1:].copy()
    df.columns = raw.iloc[header_idx]
    return df.reset_index(drop=True)

def prepare_data(raw):
    df = clean_columns(raw)
    required = ["Year", "Quarter", TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    qtext = df["Quarter"].astype("string").str.strip()
    df["Quarter"] = qtext.map(QUARTER_MAP).fillna(pd.to_numeric(qtext, errors="coerce"))
    df["Quarter"] = pd.to_numeric(df["Quarter"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=["Year", "Quarter", TARGET]).copy()
    df["Year"] = df["Year"].astype(int)
    df["Quarter"] = df["Quarter"].astype(int)
    df = df[df["Quarter"].isin([1, 2, 3, 4])]
    df = df.sort_values(["Year", "Quarter"]).reset_index(drop=True)
    if df.duplicated(["Year", "Quarter"]).any():
        raise ValueError("Duplicate Year/Quarter records found.")
    qidx = df["Year"] * 4 + df["Quarter"] - 1
    if len(qidx) > 1 and np.any(np.diff(qidx.to_numpy()) != 1):
        raise ValueError("Missing quarters detected. Lag features require consecutive quarterly rows.")
    return df

def build_supervised(df):
    work = df.copy()
    work["Elec_Lag1"] = work[TARGET]
    work["Elec_Lag2"] = work[TARGET].shift(1)
    work["Elec_Lag3"] = work[TARGET].shift(2)
    work["target"] = work[TARGET].shift(-1)
    work["target_year"] = work["Year"].shift(-1)
    work["target_quarter"] = work["Quarter"].shift(-1)
    available = [c for c in REQUESTED_FEATURES if c in work.columns]
    missing = [c for c in REQUESTED_FEATURES if c not in work.columns]
    features = available + ["Elec_Lag1", "Elec_Lag2", "Elec_Lag3"]
    X = work[features].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(work["target"], errors="coerce")
    combined = pd.concat([
        X, y.rename("target"), work["target_year"].rename("target_year"),
        work["target_quarter"].rename("target_quarter")
    ], axis=1).dropna()
    train = combined["target_year"] <= 2021
    test = combined["target_year"] > 2021
    return {
        "features": features, "missing": missing, "combined": combined,
        "X_train": combined.loc[train, features],
        "X_test": combined.loc[test, features],
        "y_train": combined.loc[train, "target"],
        "y_test": combined.loc[test, "target"],
        "test_year": combined.loc[test, "target_year"],
        "test_quarter": combined.loc[test, "target_quarter"]
    }

def model_definitions():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "Decision Tree": DecisionTreeRegressor(max_depth=3, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, min_samples_leaf=2)
    }

def fit_and_compare(ds):
    fitted, preds, rows = {}, {}, []
    for name, estimator in model_definitions().items():
        estimator.fit(ds["X_train"], ds["y_train"])
        pred = estimator.predict(ds["X_test"])
        fitted[name], preds[name] = estimator, pred
        rows.append({
            "Model": name,
            "RMSE": np.sqrt(mean_squared_error(ds["y_test"], pred)),
            "MAE": mean_absolute_error(ds["y_test"], pred),
            "R²": r2_score(ds["y_test"], pred)
        })
    return fitted, preds, pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)

# Sidebar: data upload
st.sidebar.header("Dataset")
uploaded = st.sidebar.file_uploader("Upload Excel or CSV", type=["xlsx", "xls", "csv"])
if uploaded is None:
    st.info("Upload the source Excel workbook. For your workbook, this app reads sheet '3.1.2' using skiprows=5 and skipfooter=2.")
    st.stop()

try:
    data = prepare_data(read_data(uploaded))
except Exception as exc:
    st.error(f"Could not load or prepare the dataset: {exc}")
    st.stop()

latest = data.iloc[-1]
a, b, c, d = st.columns(4)
a.metric("Quarterly observations", len(data))
b.metric("First year", int(data["Year"].min()))
c.metric("Latest year", int(data["Year"].max()))
d.metric("Latest quarter", f"{int(latest['Year'])} Q{int(latest['Quarter'])}")

tabs = st.tabs(["Overview", "Exploratory Analysis", "Quarterly Analysis", "Hypothesis Testing", "Model Comparison", "Next-Quarter Prediction"])

# Overview
with tabs[0]:
    st.subheader("Dataset preview")
    st.dataframe(data.head(10), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Data types")
        st.dataframe(data.dtypes.astype(str).rename("Data type"), use_container_width=True)
    with right:
        st.subheader("Descriptive statistics")
        st.dataframe(data.describe().T, use_container_width=True)
    annual_cols = [c for c in [TARGET, "Electricity: Large"] if c in data.columns]
    annual = data.groupby("Year")[annual_cols].agg(["min", "max", "mean"])
    fig, ax = plt.subplots(figsize=(11, 4))
    for col in annual_cols:
        ax.plot(annual.index, annual[(col, "mean")], marker="o", label=f"{col} mean")
    ax.set(title="Annual Electricity Price Trends", xlabel="Year", ylabel="Price (p/kWh)")
    ax.grid(alpha=.3); ax.legend()
    st.pyplot(fig); plt.close(fig)
    st.subheader("Annual summary")
    st.dataframe(annual.round(2), use_container_width=True)

# Exploratory analysis
with tabs[1]:
    st.subheader("Electricity price series")
    choices = [c for c in [TARGET, "Electricity: Medium", "Electricity: Average", "Electricity: Large"] if c in data.columns]
    selected = st.multiselect("Select series", choices, default=[TARGET])
    if selected:
        fig, ax = plt.subplots(figsize=(11, 4))
        x = data["Year"] + (data["Quarter"] - 1) / 4
        for col in selected:
            ax.plot(x, pd.to_numeric(data[col], errors="coerce"), marker=".", label=col)
        ax.set(xlabel="Year", ylabel="Price (p/kWh)", title="Quarterly Electricity Prices")
        ax.grid(alpha=.3); ax.legend()
        st.pyplot(fig); plt.close(fig)
    numeric = data.select_dtypes(include=np.number)
    corr_target = st.selectbox("Correlation target", list(numeric.columns), index=list(numeric.columns).index(TARGET))
    corr = numeric.corr()[corr_target].drop(labels=[corr_target]).dropna().to_frame("Correlation")
    corr["Absolute correlation"] = corr["Correlation"].abs()
    st.subheader("Correlation ranking")
    st.dataframe(corr.sort_values("Absolute correlation", ascending=False).round(3), use_container_width=True)
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, annot=False, ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig); plt.close(fig)

# Quarterly analysis
with tabs[2]:
    st.subheader("Quarterly price behaviour")
    qavg = data.groupby(["Year", "Quarter"])[TARGET].mean().reset_index()
    fig, ax = plt.subplots(figsize=(11, 4))
    for q in [1, 2, 3, 4]:
        sub = qavg[qavg["Quarter"] == q]
        ax.plot(sub["Year"], sub[TARGET], marker="o", label=f"Q{q}")
    ax.set(xlabel="Year", ylabel="Price (p/kWh)", title="Quarterly Electricity Small Prices")
    ax.grid(alpha=.3); ax.legend(title="Quarter")
    st.pyplot(fig); plt.close(fig)
    means = qavg.groupby("Quarter")[TARGET].mean().reindex([1, 2, 3, 4])
    c1, c2, c3 = st.columns(3)
    c1.metric("Highest average quarter", f"Q{int(means.idxmax())}")
    c2.metric("Lowest average quarter", f"Q{int(means.idxmin())}")
    c3.metric("Difference", f"{(means.max()-means.min())/means.min()*100:.1f}%" if means.min() else "N/A")
    fig, ax = plt.subplots(figsize=(7, 4))
    means.plot(kind="bar", rot=0, ax=ax)
    ax.set(xlabel="Quarter", ylabel="Average price (p/kWh)", title="Average Price by Quarter")
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"], rotation=0); ax.grid(axis="y", alpha=.3)
    st.pyplot(fig); plt.close(fig)
    pivot = qavg.pivot(index="Year", columns="Quarter", values=TARGET).reindex(columns=[1, 2, 3, 4])
    pivot.columns = ["Q1", "Q2", "Q3", "Q4"]
    fig, ax = plt.subplots(figsize=(9, max(5, len(pivot)*.22)))
    sns.heatmap(pivot, cmap="YlOrRd", linewidths=.3, ax=ax, cbar_kws={"label": "Price (p/kWh)"})
    ax.set(title="Quarterly Price Heatmap", xlabel="Quarter", ylabel="Year")
    st.pyplot(fig); plt.close(fig)
    pivot["Period"] = np.where(pivot.index <= 2020, "Before 2021", "2021 onwards")
    comparison = pivot.groupby("Period")[["Q1", "Q2", "Q3", "Q4"]].mean()
    st.subheader("Before and after 2021")
    st.dataframe(comparison.round(2), use_container_width=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    comparison.T.plot(kind="bar", ax=ax)
    ax.set(xlabel="Quarter", ylabel="Average price (p/kWh)", title="Quarterly Prices Before and After 2021")
    ax.tick_params(axis="x", rotation=0); ax.grid(axis="y", alpha=.3)
    st.pyplot(fig); plt.close(fig)

# Hypothesis testing
with tabs[3]:
    st.subheader("Long-term linear trend")
    ytrend = data[TARGET].dropna()
    xtrend = np.arange(len(ytrend))
    result = linregress(xtrend, ytrend)
    c1, c2, c3 = st.columns(3)
    c1.metric("Slope per quarter", f"{result.slope:.4f}")
    c2.metric("R²", f"{result.rvalue**2:.4f}")
    c3.metric("P-value", f"{result.pvalue:.3e}")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.scatter(xtrend, ytrend, alpha=.5, label="Observed")
    ax.plot(xtrend, result.intercept + result.slope*xtrend, color="red", label="Linear trend")
    ax.set(xlabel="Quarterly observation index", ylabel="Price (p/kWh)", title="Long-Term Electricity Price Trend")
    ax.grid(alpha=.3); ax.legend()
    st.pyplot(fig); plt.close(fig)
    st.warning("Quarterly observations may be autocorrelated. The conventional linregress p-value does not adjust for serial correlation; interpret it cautiously.")

# Model comparison
with tabs[4]:
    st.subheader("Next-quarter model comparison")
    ds = build_supervised(data)
    if ds["X_train"].empty or ds["X_test"].empty:
        st.error("Training or test data is empty. Check the date range and missing values.")
        st.stop()
    fitted, predictions, metrics = fit_and_compare(ds)
    if ds["missing"]:
        st.warning("Requested columns not found and excluded: " + ", ".join(ds["missing"]))
    st.write(f"Training rows: **{len(ds['X_train'])}** | Test rows: **{len(ds['X_test'])}** | Features: **{len(ds['features'])}**")
    st.dataframe(metrics.style.format({"RMSE":"{:.4f}", "MAE":"{:.4f}", "R²":"{:.4f}"}), use_container_width=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(metrics["Model"], metrics["RMSE"])
    ax.set(title="Test RMSE by Model (lower is better)", ylabel="RMSE")
    ax.tick_params(axis="x", rotation=20); ax.grid(axis="y", alpha=.3)
    st.pyplot(fig); plt.close(fig)
    chosen = st.selectbox("Inspect predictions", list(fitted.keys()))
    result_table = pd.DataFrame({
        "Target year": ds["test_year"].to_numpy(),
        "Target quarter": ["Q"+str(int(q)) for q in ds["test_quarter"]],
        "Actual price": ds["y_test"].to_numpy(),
        "Predicted price": predictions[chosen]
    })
    result_table["Prediction error"] = result_table["Actual price"] - result_table["Predicted price"]
    st.dataframe(result_table.round(3), use_container_width=True)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(result_table["Actual price"], marker="o", label="Actual")
    ax.plot(result_table["Predicted price"], marker="x", label="Predicted")
    ax.set(title=f"Actual vs Predicted: {chosen}", xlabel="Test observation", ylabel="Price (p/kWh)")
    ax.grid(alpha=.3); ax.legend()
    st.pyplot(fig); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(result_table["Actual price"], result_table["Predicted price"], alpha=.7)
    lo = min(result_table["Actual price"].min(), result_table["Predicted price"].min())
    hi = max(result_table["Actual price"].max(), result_table["Predicted price"].max())
    ax.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
    ax.set(xlabel="Actual price", ylabel="Predicted price", title=f"Prediction Fit: {chosen}")
    ax.grid(alpha=.3); ax.legend()
    st.pyplot(fig); plt.close(fig)

# Next-quarter prediction
with tabs[5]:
    st.subheader("Next-quarter estimate")
    ds = build_supervised(data)
    if ds["combined"].empty:
        st.error("There are no complete labelled observations to train a model.")
        st.stop()
    choice = st.selectbox("Forecasting model", list(model_definitions().keys()), key="forecast_model")
    # Fit on all complete labelled observations for the final demonstration forecast.
    X_all = ds["combined"][ds["features"]]
    y_all = ds["combined"]["target"]
    forecast_model = model_definitions()[choice]
    forecast_model.fit(X_all, y_all)

    latest_features = data.copy()
    latest_features["Elec_Lag1"] = latest_features[TARGET]
    latest_features["Elec_Lag2"] = latest_features[TARGET].shift(1)
    latest_features["Elec_Lag3"] = latest_features[TARGET].shift(2)
    latest_X = latest_features[ds["features"]].apply(pd.to_numeric, errors="coerce").dropna()

    if latest_X.empty:
        st.error("The latest row is missing one or more required model inputs.")
    else:
        latest_row = latest_X.iloc[[-1]]
        latest_idx = latest_row.index[0]
        yr, q = int(data.loc[latest_idx, "Year"]), int(data.loc[latest_idx, "Quarter"])
        next_year, next_q = (yr+1, 1) if q == 4 else (yr, q+1)
        st.write(f"Latest input quarter: **{yr} Q{q}**")
        if st.button("Generate next-quarter prediction"):
            estimate = forecast_model.predict(latest_row)[0]
            st.metric(f"Predicted price for {next_year} Q{next_q}", f"{estimate:.2f} p/kWh")
            st.caption("This estimate assumes all current-quarter fuel-price inputs are available at forecast time.")
            with st.expander("View input features"):
                st.dataframe(latest_row.T.rename(columns={latest_row.index[0]: "Input value"}))

st.sidebar.markdown("---")
st.sidebar.caption("Educational forecasting prototype. Predictions are estimates, not guaranteed market prices.")
