# Income Estimator: Evaluation & Rebuild

Evaluating a third-party annual income estimator used for credit risk decisions, quantifying where it fails, and building a replacement model from raw credit bureau and demographic data.

## Business Problem

Lenders often don't have verified income for applicants and instead rely on an estimated annual income model to support underwriting decisions. If that estimator is systematically wrong for certain income levels or demographic groups, it can lead to mispriced risk and unfair outcomes. This project:

1. **Audits** an existing income estimator against ~46K records of actual (self-reported/verified) annual income
2. **Diagnoses** where and for whom the estimator breaks down
3. **Builds** an alternative model from credit bureau data (loan history, balances, credit score, utilization) and demographics to see whether it can do better

## Key Findings

- The existing estimator is **directionally reasonable but systematically biased**: it under-predicts income for higher earners and over-predicts for lower earners, rather than being randomly noisy.
- On the full dataset (incl. extreme outliers), the estimator explains almost none of the variance (R² = 0.05). After removing income values above ₹1 crore (188 of 46,187 rows — clear outliers/data errors), performance improves but remains weak (R² = 0.14, MAE ≈ ₹5.8L).
- **Bias grows with income bracket** — the top income bracket shows a mean underestimation of roughly ₹1.6M, far worse than any other bracket (see `outputs/figures/bias_by_income_bracket.png`). This is the project's core insight: the estimator isn't just imprecise, it fails in a specific, predictable direction for high earners.
- Bias also shows up by occupation and city tier, though less dramatically than by income level.
- A model trained directly on credit bureau features (account mix, balances, credit history length, credit score) performs better than the original estimator but still only explains ~35% of income variance (R² = 0.35 after outlier handling and tuning), suggesting income is inherently hard to predict from credit behavior alone — useful as a supporting signal, not a standalone source of truth.

## Approach

**1. Estimator evaluation** (`notebooks/01_estimator_evaluation.ipynb`)
Merged demographic data with the existing estimator's output, computed error (`Estimated − Actual`), identified and removed extreme outliers via IQR, and measured MAE/RMSE/R² on the full vs. cleaned data. Broke down mean error by income bracket, occupation, gender, and city tier to find where bias concentrates.

**2. Feature engineering** (`notebooks/02_data_cleaning.ipynb`)
Built a modeling dataset from raw credit bureau records: aggregated per-customer stats (number of accounts, total sanctioned amount, balances, credit limit, average installment, past-due amounts), loan-type mix (one row per loan category), and credit history length in years. Merged with demographics and handled missing values (dropped missing target, flagged and imputed missing credit scores, treated missing occupation as its own category).

**3. Model building** (`notebooks/03_model_building.ipynb`)
One-hot encoded categoricals, trained a Random Forest baseline, removed the same income outliers identified during evaluation, retrained, then compared against XGBoost and a tuned Random Forest (adjusted depth/leaf size). Extracted feature importances to identify the strongest predictors of income.

## Results

| Model                    | Data             | MAE (₹) | RMSE (₹)  | R²       |
| ------------------------ | ---------------- | ------- | --------- | -------- |
| Existing estimator       | Full data        | 668,026 | 2,405,432 | 0.05     |
| Existing estimator       | Outliers removed | 584,698 | 1,126,292 | 0.14     |
| Random Forest (baseline) | Outliers removed | 687,384 | 1,928,068 | 0.16     |
| Random Forest (tuned)    | Outliers removed | 538,558 | 981,483   | **0.35** |
| XGBoost                  | Outliers removed | 560,286 | 1,009,691 | 0.32     |

## Repo Structure

```
├── data/
│   ├── raw/                  # Demographic details, credit bureau records, original estimator output
│   └── processed/            # Cleaned, feature-engineered modeling dataset
├── notebooks/
│   ├── 01_estimator_evaluation.ipynb   # Audit of the existing estimator
│   ├── 02_data_cleaning.ipynb          # Feature engineering from credit bureau data
│   └── 03_model_building.ipynb         # Model training and comparison
└── outputs/
    └── figures/               # Saved charts (bias by bracket, error distribution, feature importance, etc.)
```

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, seaborn/matplotlib

## Limitations & Next Steps

- R² of 0.35 indicates credit bureau features alone leave most income variance unexplained — income likely depends on factors not captured here (employment sector, tenure, region-level cost of living).
- The outlier threshold (₹1 crore) was chosen heuristically; a more principled approach (e.g. flagging via multiple bureau signals) would be worth exploring.
- Next steps: test additional features (pincode-level income proxies, employment sector if available), try quantile regression to better capture the bracket-dependent bias, and validate the new model's bias profile the same way the original estimator was audited here.
