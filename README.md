# Streamlit-Application-ECB-exchange-rate-Forecasting-
An interactive Streamlit application for analysing and forecasting Great Britain’s quarterly electricity prices using Python, exploratory data analysis, statistical hypothesis testing, and machine learning models.

# GB Electricity Price Analytics & Forecasting

An interactive analytics and machine learning application built with **Streamlit** to explore, analyse, and predict Great Britain's quarterly industrial electricity prices. The project focuses on `Electricity: Small [Note 3]`, using historical electricity prices, multi-fuel market indicators, and autoregressive lag features to investigate price trends and estimate next-quarter prices.

## 🌟 Project Highlights

- **Automated Data Ingestion:** Supports Excel (`.xlsx`, `.xls`) and CSV uploads, with automatic header detection, column cleaning, and data validation.
- **Time-Series Data Preparation:** Validates quarterly observations, identifies duplicate records, and checks for missing quarters before constructing lag features.
- **Feature Engineering:** Combines historical electricity prices with fuel-price indicators from natural gas, coal, heavy fuel oil, and gas oil markets.
- **Chronological Model Evaluation:** Uses a time-based train-test split, training on observations with target years up to and including 2021 and testing on target years after 2021.
- **Statistical Analysis:** Investigates long-term price trends and highlights the limitations of conventional regression p-values when observations may be autocorrelated.
- **Interactive Visualisation:** Provides quarterly comparisons, correlation analysis, annual summaries, and actual-versus-predicted model performance.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Dashboard | Streamlit |
| Data processing | Pandas, NumPy |
| Data cleaning | Python, Regular Expressions |
| Statistical analysis | SciPy |
| Machine learning | Scikit-learn |
| Visualisation | Matplotlib, Seaborn |
| Data input | Excel, CSV |

## 📊 Application Features

### 1. Data Ingestion & Overview

- Upload Excel workbooks or CSV files directly through the application.
- Reads the Excel worksheet named `3.1.2`.
- Automatically identifies the header row in the supported input format.
- Displays dataset size, date coverage, and latest available quarter.
- Provides descriptive statistics and annual electricity price summaries.

### 2. Exploratory Data Analysis

- Visualises quarterly electricity price movements.
- Compares available electricity price categories, including Small, Medium, Average, and Large.
- Generates correlation rankings to explore relationships between electricity and fuel prices.
- Displays a correlation heatmap for numerical variables.

### 3. Quarterly Seasonality & Price Analysis

- Compares electricity prices across Q1, Q2, Q3, and Q4.
- Calculates average prices for each quarter.
- Identifies quarters with the highest and lowest average prices.
- Uses a Year × Quarter heatmap to visualise changes in price patterns over time.
- Compares quarterly averages before and after 2021 to explore changes in market behaviour.

### 4. Statistical Trend Analysis

Uses `scipy.stats.linregress` to investigate the long-term linear trend in electricity prices.

Reports:
- Slope per quarterly observation.
- Coefficient of determination (R²).
- P-value.
- Observed prices against the fitted linear trend.

**Statistical consideration:** Quarterly observations may exhibit autocorrelation. Conventional linear regression p-values do not account for this, so statistical significance should be interpreted cautiously.

### 5. Machine Learning Model Comparison

Compares four regression algorithms:

- **Linear Regression:** Establishes a baseline linear relationship.
- **Ridge Regression:** Applies L2 regularisation to reduce sensitivity to correlated features.
- **Decision Tree Regressor:** Captures non-linear relationships using decision rules.
- **Random Forest Regressor:** Combines multiple decision trees to improve predictive robustness.

Model performance is evaluated using:

| Metric | Purpose |
|---|---|
| RMSE | Measures prediction error, penalising larger errors |
| MAE | Measures average absolute prediction error |
| R² | Measures the proportion of target variance explained by the model |

The application also provides:
- Model performance comparisons.
- Actual versus predicted price plots.
- Prediction scatter plots.
- Individual prediction errors.

### 6. Next-Quarter Price Prediction

- Allows the user to select a regression model.
- Retrains the selected model using all available complete labelled observations.
- Generates an estimate for the quarter following the latest available observation.
- Displays the predicted electricity price in p/kWh.
- Provides an expandable view of the input features used.

The prediction uses current-quarter fuel-price indicators and historical electricity-price lags. Therefore, the relevant fuel-price inputs must be available at the time the forecast is made.

## 🚀 Installation & Usage

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

### 4. Upload your dataset

Use the sidebar to upload:
- An Excel workbook containing the `3.1.2` worksheet.
- A CSV file containing the required `Year`, `Quarter`, and `Electricity: Small [Note 3]` columns.

The application also uses available fuel-price features for model training. Requested features that are absent from the dataset are excluded from the model.

## 📁 Project Structure

```text
GB-Electricity-Price-Forecasting/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚠️ Limitations & Future Improvements

- Investigate more advanced time-series forecasting methods.
- Evaluate model performance using rolling or expanding-window validation.
- Investigate autocorrelation and residual behaviour.
- Explore feature importance and model interpretability.
- Examine whether changes in energy-market conditions affect model performance over time.
- Incorporate forecasts of fuel prices when actual current-quarter fuel-price inputs are unavailable.

**Disclaimer:** This is an educational and analytical forecasting prototype. Predictions are estimates based on historical observations and supplied input variables, not guaranteed future market prices.
