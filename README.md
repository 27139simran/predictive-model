# Walmart Weekly Sales Forecasting Pipeline

## Objective

This project builds a time-aware regression pipeline to forecast Walmart weekly sales at the store-department-week level. The goal is not to classify outcomes, but to predict a continuous dollar value as reliably as possible on unseen future periods.

The notebook implements the full workflow:

- load and validate the cleaned Walmart dataset
- clean the target and enforce modeling constraints
- engineer calendar features
- compare a linear baseline against a tree-based model
- tune the Decision Tree with leak-free time-series cross-validation
- evaluate on a strict future holdout window
- export prediction and audit-ready business payloads

## Why This Project Matters

Retail demand is not linear. Sales change with store size, department behavior, seasonality, holidays, and local economic conditions. A useful forecasting system therefore has to do two things:

- predict future sales with low error
- explain where it fails, especially on high-impact weeks

This repository does both.

## Architecture / Workflow

The pipeline is implemented in [notebooks/walmart_sales_forecasting.ipynb](notebooks/walmart_sales_forecasting.ipynb).

Core tools and responsibilities:

- `Pathlib`: project-relative file resolution
- `Pandas`: ingestion, cleaning, date handling, feature engineering, reporting payloads
- `NumPy`: numerical operations and clipping negative predictions
- `scikit-learn`:
  - `LinearRegression` for the baseline
  - `DecisionTreeRegressor` for the non-linear model
  - `ColumnTransformer`, `Pipeline`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler` for preprocessing
  - `TimeSeriesSplit` for chronological validation
  - `RandomizedSearchCV` for hyperparameter tuning without leakage
- `SciPy`: `randint` search spaces for randomized tuning
- `Matplotlib` and `Seaborn`: performance and feature-importance visual analysis
- `SHAP`: feature impact interpretation for the selected tree model

Workflow summary:

1. Load `data/raw/walmart_cleaned.csv`.
2. Parse `Date` and remove non-positive sales rows.
3. Create calendar features: `Year`, `Month`, and `Week`.
4. Split the data chronologically into:
   - training window: `2010-02-05` to `2012-04-06`
   - holdout window: `2012-04-13` to `2012-10-26`
5. Benchmark Linear Regression vs Decision Tree on rolling time-series validation.
6. Tune the Decision Tree with `RandomizedSearchCV` using date-aware folds from `TimeSeriesSplit`.
7. Refit the best model and evaluate it on the unseen holdout period.
8. Export business-facing outputs, including enriched predictions and row-level error analysis.

## Dataset Note

This repository uses a cleaned Walmart weekly sales dataset stored at:

`data/raw/walmart_cleaned.csv`

Observed data range:

- rows before cleaning: `421,570`
- rows after removing non-positive sales: `420,212`
- stores: `45`
- departments: `81`
- weeks: `143`
- date range: `2010-02-05` to `2012-10-26`

Important note:

- there is no separate Kaggle-style future `test.csv` in this workspace
- exported predictions are therefore generated for the true chronological holdout slice, not for an external unseen competition file

## Model Strategy

This is a regression project, so classification metrics such as accuracy, precision, recall, and F1-score are not appropriate.

The correct evaluation metrics here are:

- `MAE`: average dollar error per prediction
- `RMSE`: larger penalty for large misses
- `R2`: proportion of variance explained

To avoid leaking future information into the past, model selection was done with chronological validation only.

## Final Results

### Holdout Benchmark

Performance on the unseen holdout window:

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Tuned Decision Tree | 3994.32 | 6682.62 | 0.9075 |
| Linear Regression | 7254.34 | 11871.05 | 0.7082 |

### Tuning Improvement

Decision Tree before and after hyperparameter tuning:

| Decision Tree Version | MAE | RMSE | R2 | max_depth | min_samples_split | min_samples_leaf |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Tree | 6933.34 | 9792.00 | 0.8015 | 15 | 20 | 1 |
| Tuned Tree | 3994.32 | 6682.62 | 0.9075 | 30 | 93 | 6 |

What changed after tuning:

- MAE improved by `2939.02`
- RMSE improved by `3109.38`
- R2 improved by `0.1061`

## Key Insights

- The tuned Decision Tree materially outperformed the linear baseline on every holdout metric.
- The strongest overall business statement is: the final model is off by about `$3,994` on average per store-department-week on unseen future data.
- The model explains about `90.75%` of the variance in weekly sales on the holdout period.
- The worst prediction failures are concentrated in extreme demand spikes, especially around `Dept 3` and `Dept 93`.
- The top 10 worst misses were `10/10` under-predictions, which means the main failure mode is missing sharp upward spikes rather than over-forecasting routine demand.
- According to the notebook's feature-importance and SHAP analysis, the most influential drivers are `Dept`, `Size`, `Store`, `Week`, and `Type`.

## How To Present This Project

If you need to explain this to a judge, reviewer, or business stakeholder, use this framing:

> This is a regression problem because the target is weekly sales, which is a continuous numeric value. That is why the project is evaluated with MAE, RMSE, and R2 instead of classification metrics like accuracy or F1-score. To keep the evaluation realistic, the model was tested on a future holdout period it had never seen before. The final tuned Decision Tree achieved an MAE of about $3,994 and an R2 of 0.91, which shows strong predictive performance on unseen future weeks.

Short version:

- this is forecasting, not classification
- use error metrics, not accuracy/F1
- the final model is significantly better than the linear baseline
- the biggest remaining weakness is under-predicting rare demand spikes

## Generated Artifacts

After running the notebook, the main outputs are:

### Processed Data

- `data/processed/walmart_predictions.csv`
  - lean prediction contract with `Id` and `Predicted_Weekly_Sales`
- `data/processed/walmart_enriched_predictions.csv`
  - business payload with context, actuals, predictions, and error deltas

### Reports

- `reports/walmart_model_benchmark.csv`
- `reports/walmart_model_delta_report.csv`
- `reports/walmart_rolling_cv_summary.csv`
- `reports/walmart_tree_tuning_report.csv`
- `reports/walmart_tree_tuning_delta_report.csv`
- `reports/walmart_error_analysis.csv`
- `reports/walmart_top_10_worst_prediction_failures.csv`
- `reports/walmart_top_10_error_direction_summary.csv`

## Repository Structure

```text
predictive modeling/
|-- data/
|   |-- raw/
|   |   `-- walmart_cleaned.csv
|   `-- processed/
|       |-- walmart_predictions.csv
|       `-- walmart_enriched_predictions.csv
|-- notebooks/
|   `-- walmart_sales_forecasting.ipynb
|-- reports/
|   |-- walmart_model_benchmark.csv
|   |-- walmart_model_delta_report.csv
|   |-- walmart_rolling_cv_summary.csv
|   |-- walmart_tree_tuning_report.csv
|   |-- walmart_tree_tuning_delta_report.csv
|   |-- walmart_error_analysis.csv
|   |-- walmart_top_10_worst_prediction_failures.csv
|   `-- walmart_top_10_error_direction_summary.csv
`-- src/
    |-- data/
    |-- explainability/
    |-- features/
    `-- models/
```

Note: `src/` is scaffolded for future modularization. The current end-to-end implementation lives in the notebook.

## How To Run

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Make sure the raw dataset exists

Place the cleaned dataset here:

```text
data/raw/walmart_cleaned.csv
```

### 4. Launch the notebook

```bash
jupyter notebook notebooks/walmart_sales_forecasting.ipynb
```

Or open the notebook directly in VS Code and run all cells from top to bottom.

### 5. Verify outputs

At the end of execution, confirm that these files are regenerated:

- `data/processed/walmart_predictions.csv`
- `data/processed/walmart_enriched_predictions.csv`
- `reports/walmart_model_benchmark.csv`
- `reports/walmart_tree_tuning_report.csv`
- `reports/walmart_top_10_worst_prediction_failures.csv`

## What To Understand When Reading The Outputs

- `walmart_predictions.csv` is the minimal prediction export.
- `walmart_enriched_predictions.csv` is the business-facing audit file.
- `walmart_model_benchmark.csv` tells you which model won on the holdout period.
- `walmart_tree_tuning_report.csv` proves whether tuning helped.
- `walmart_top_10_worst_prediction_failures.csv` tells you where the model fails hardest.
- `walmart_top_10_error_direction_summary.csv` tells you whether the worst misses are mostly over-predictions or under-predictions.

## Limitations

- The project is notebook-first rather than package-first.
- The Decision Tree still misses rare, extreme sales spikes.
- No external production inference dataset is included in this workspace.
- The current model family is strong, but ensembles such as Random Forest, Gradient Boosting, or XGBoost may improve spike handling further.

## Next Improvements

- move preprocessing and training code into `src/`
- add a reproducible training script outside the notebook
- compare against additional tree ensembles
- add holiday-proximity and lag-based demand features
- build a dashboard on top of the enriched business payload
