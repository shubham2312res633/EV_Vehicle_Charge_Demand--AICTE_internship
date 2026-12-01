# EV Adoption Forecasting

A machine-learning project that analyzes historical electric-vehicle (EV) registration counts and forecasts monthly EV adoption at county level. The project uses a **Random Forest Regressor** with time-derived, lag, rolling-average, percentage-change, and growth-trend features.

> **Project scope:** The prediction target is `Electric Vehicle (EV) Total` (the monthly EV count in a county-level record). Charging-station demand, charging sessions, or the number of charging stations are not directly predicted by the current model; infrastructure planning is a potential downstream use of the EV-adoption forecasts.

## Problem statement

EV adoption changes over time and varies by location. Understanding historical county-level registration patterns can help explore where EV adoption is increasing and where future growth may occur.

This project uses historical registration records to:

- explore EV counts and their distribution across counties and vehicle-use categories;
- engineer time-series features from historical EV counts;
- train and tune a regression model to estimate monthly EV totals;
- generate recursive forecasts for a selected county for the next **36 months**; and
- compare historical and forecast trends, including cumulative EV counts.

## Dataset

The notebook uses the **Electric Vehicle Population by County** CSV dataset.

- **Source:** [Kaggle — Electric Vehicle Population Size 2024](https://www.kaggle.com/datasets/sahirmaharajj/electric-vehicle-population-size-2024/data)
- **Raw file:** `Electric_Vehicle_Population_By_County.csv`
- **Raw dimensions:** 20,819 rows × 10 columns
- **Date coverage in the uploaded CSV:** January 31, 2017 to February 29, 2024
- **Geography:** The uploaded raw CSV contains 50 distinct state codes and county-level records.

The source columns used or explored include:

| Column | Description |
|---|---|
| `Date` | Monthly vehicle-registration snapshot date |
| `County` | County name |
| `State` | State code |
| `Vehicle Primary Use` | Primary use category, such as Passenger or Truck |
| `Battery Electric Vehicles (BEVs)` | Battery-electric vehicle count |
| `Plug-In Hybrid Electric Vehicles (PHEVs)` | Plug-in hybrid vehicle count |
| `Electric Vehicle (EV) Total` | Total EV count; **model target** |
| `Non-Electric Vehicle Total` | Non-electric vehicle count |
| `Total Vehicles` | Total registered vehicles |
| `Percent Electric Vehicles` | EV share expressed as a percentage |

### Preprocessed data

The notebook saves the engineered dataset as `preprocessed_ev_data.csv`.

- **Dimensions:** 12,573 rows × 23 columns
- Includes cleaned numeric counts, date fields, county encoding, lag features, rolling averages, percentage-change features, cumulative EV counts, and a growth-slope feature.

The notebook converts dates to datetime, fills missing county/state labels with `Unknown`, converts count fields to numeric values, caps outliers in `Percent Electric Vehicles` using IQR bounds, creates time-series features, and drops rows with unavailable lag/trend values.

> **Dataset note:** The notebook's introductory text describes Washington State registration data, while the uploaded CSV itself contains 50 distinct state codes. The README describes the contents of the uploaded CSV; confirm the dataset's original geographic scope and source metadata before making a narrower claim.

## Methodology

### 1. Exploratory data analysis

The notebook inspects dataset dimensions, data types, missing values, outliers, EV totals, and county-level differences. It also compares BEV, PHEV, EV, and non-EV counts.

### 2. Feature engineering

Records are sorted by `County` and `Date`. The model uses the following nine features:

| Feature | Meaning |
|---|---|
| `months_since_start` | Sequential month index for a county |
| `county_encoded` | Label-encoded county name |
| `ev_total_lag1` | EV total from the previous month |
| `ev_total_lag2` | EV total from two months earlier |
| `ev_total_lag3` | EV total from three months earlier |
| `ev_total_roll_mean_3` | Rolling mean of the previous three monthly EV totals |
| `ev_total_pct_change_1` | One-month percentage change in EV total |
| `ev_total_pct_change_3` | Three-month percentage change in EV total |
| `ev_growth_slope` | Six-month rolling linear slope of cumulative EV count |

**Target:** `Electric Vehicle (EV) Total`

### 3. Model training and hyperparameter search

The notebook trains a `RandomForestRegressor` and tunes it with `RandomizedSearchCV`.

- Base estimator: `RandomForestRegressor(random_state=42)`
- Search iterations: 30 parameter combinations
- Cross-validation: 3 folds
- Search scoring: R²
- Train/test split: 90% / 10%, using `shuffle=False`

**Best parameters recorded in the notebook:**

| Parameter | Value |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 15 |
| `min_samples_split` | 4 |
| `min_samples_leaf` | 1 |
| `max_features` | `None` |

### 4. Evaluation

The notebook reports the following test metrics:

| Metric | Reported value |
|---|---:|
| Mean Absolute Error (MAE) | 0.01 |
| Root Mean Squared Error (RMSE) | 0.06 |
| R² score | 1.00 |

These are the values printed by the current notebook, **not a verified estimate of real-world forecasting performance**. See [Validation caveats](#validation-caveats) before interpreting them.

### 5. County-level forecasting

The notebook demonstrates forecasting for a selected county (the example in the notebook is `Kings`) and creates forecasts for 36 future months. Each new prediction is fed back into the lag/history features to produce the next month's prediction (recursive forecasting).

It also loops through eligible counties, generates 36-month forecasts, calculates cumulative EV counts for visualization, and plots the five counties with the largest final cumulative values in that output.

## Model artifact

The trained estimator is saved as:

```text
forecasting_ev_model.pkl
```

The uploaded artifact contains a `sklearn.ensemble.RandomForestRegressor` with 200 trees. Its serialized metadata records scikit-learn version **1.7.0**.

The notebook also demonstrates loading the artifact with `joblib.load()` and generating a prediction from a row of test features.

> **Security and compatibility:** Only load pickle/joblib files from sources you trust. Python pickle-based model files can execute code during loading. Use a compatible scikit-learn environment; the uploaded model records version 1.7.0.

## Repository structure

Keep the files in the repository root (or update the paths in the notebook if you place them in subfolders):

```text
EV-Adoption-Forecasting/
├── README.md
├── EV_Adoption_Forecasting.ipynb
├── Electric_Vehicle_Population_By_County.csv
├── preprocessed_ev_data.csv
└── forecasting_ev_model.pkl
```

The uploaded notebook and model currently have duplicate-copy suffixes such as `(1)` in their filenames. For a clean Git repository, keep one copy of each and rename them to the names shown above.

## Getting started

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd EV-Adoption-Forecasting
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

The notebook imports NumPy, pandas, Matplotlib, Seaborn, scikit-learn, and joblib. Jupyter is required to run the notebook.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn==1.7.0 joblib jupyter
```

### 4. Run the notebook

Make sure the raw CSV is in the same directory as the notebook, then run:

```bash
jupyter notebook
```

Open `EV_Adoption_Forecasting.ipynb` and run the cells in order. The notebook creates `preprocessed_ev_data.csv` and saves the trained model as `forecasting_ev_model.pkl`.

## Load the saved model

The following example uses an existing feature row from the preprocessed CSV. It demonstrates loading and calling the saved estimator; it is **not** a complete pipeline for preparing a brand-new county/month input.

```python
import joblib
import pandas as pd

FEATURES = [
    "months_since_start",
    "county_encoded",
    "ev_total_lag1",
    "ev_total_lag2",
    "ev_total_lag3",
    "ev_total_roll_mean_3",
    "ev_total_pct_change_1",
    "ev_total_pct_change_3",
    "ev_growth_slope",
]

model = joblib.load("forecasting_ev_model.pkl")
processed = pd.read_csv("preprocessed_ev_data.csv")

X_sample = processed.loc[:, FEATURES].iloc[[0]]
predicted_ev_total = model.predict(X_sample)[0]

print(f"Predicted monthly EV total: {predicted_ev_total:.2f}")
```

For predictions on new data, you must reproduce the training feature engineering and use the same county-to-integer mapping. The notebook creates a `LabelEncoder` in memory but does not save that encoder separately with the model artifact.

## Validation caveats

Review these issues before presenting the reported metrics as evidence of forecasting accuracy or using the model for decisions:

1. **Target leakage in engineered features:** `ev_total_pct_change_1` and `ev_total_pct_change_3` are calculated from the current row's EV total and prior rows. `ev_growth_slope` is based on cumulative EV values that also include the current row. Since the current row's EV total is the target, these calculations expose information from the target period to the model. This can make evaluation scores look unrealistically strong.
2. **The test split is not a clean per-county time holdout:** The data is sorted by county and date, then split with `shuffle=False`. This holds out the final 10% of the globally sorted table, rather than testing on future dates for every county.
3. **County names are encoded without state:** `county_encoded` is created from `County` alone. Counties with the same name in different states may therefore be conflated. A state-and-county key would better represent geographic identity.
4. **The encoder is not saved:** The fitted `LabelEncoder` mapping is needed to encode counties consistently for new predictions, but only the regressor is saved in the uploaded pickle.
5. **Recursive forecasts accumulate error:** Each predicted month becomes input to later months, so errors can compound across the 36-month horizon.
6. **EV counts are not charging demand:** The model predicts EV registration totals, not charging demand, charging sessions, or required charger counts.

### Recommended next improvements

- Recompute percentage-change and growth-slope features using **past observations only** (shift the features so the target month's EV total is never used as an input).
- Create a date-based validation strategy that evaluates predictions on genuinely future months, ideally across multiple counties.
- Encode geography with a stable `(State, County)` identifier and save the encoder or a complete preprocessing/model pipeline.
- Compare the model against simple baselines, such as last-month value and a three-month moving average.
- Report per-county and per-horizon errors in addition to a single aggregate score.
- Add prediction intervals or uncertainty analysis before using forecasts for infrastructure planning.

## Future scope

- Build a reproducible prediction pipeline that accepts a state, county, and forecast horizon.
- Add model comparison with time-series baselines and other regressors.
- Track model performance over time and retrain as new registration data becomes available.
- Explore a separate model that translates EV adoption forecasts into charging-infrastructure demand using additional charger, utilization, and charging-behavior data.

## Disclaimer

This project is for educational and analytical purposes. Forecasts are estimates based on historical registration data and should not be treated as guaranteed outcomes or as the sole basis for infrastructure, investment, or policy decisions.

## Author

Add your name, GitHub profile, and contact details here.
