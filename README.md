# Hospital Length-of-Stay Prediction — Machine Learning

An **end-to-end, leakage-safe regression pipeline** that predicts a patient's
**hospital length-of-stay (days)** from clinical and demographic records, with
model benchmarking and feature-importance analysis.

> Regression on a healthcare dataset of **30,000 patients × 20 features**
> (age, gender, glucose, blood pressure, BMI, medical condition, and more).

## Results

| Model | MAE (days) | RMSE | R² |
| --- | --- | --- | --- |
| Baseline (median) | 1.86 | — | — |
| **Random Forest (final)** | **1.32** | **1.74** | **0.61** |

Benchmarked **Linear Regression, Ridge, Random Forest, and Gradient Boosting** against a
median baseline. Random Forest performed best, explaining **~61% of the variance** in
length-of-stay and cutting error well below the baseline.

## Top risk factors

![Feature importance — top factors influencing length of stay](assets/cell13.png)

## Approach — built to avoid data leakage

- **EDA & missingness:** ~15% missing across several columns; analyzed on the training split only
- **Split before impute:** train/test split performed **before** any imputation to prevent leakage
- **Missing-value indicator flags:** binary flags so the model can learn from *informative* missingness
- **High-cardinality handling:** collapsed rare categories (top-N → `Other`), mapped consistently to test
- **Preprocessing** via `ColumnTransformer`:
  - Numeric → median imputation + `StandardScaler`
  - Categorical → constant imputation + `OneHotEncoder(handle_unknown='ignore')`
- **Baseline:** `DummyRegressor(strategy='median')`
- **Models:** Linear, Ridge, Random Forest, Gradient Boosting
- **Evaluation:** MAE, RMSE, R² + feature-importance ranking
- **Persistence:** fitted preprocessor and model saved with `joblib`

## Tech Stack

Python · Scikit-learn (`Pipeline`, `ColumnTransformer`) · Pandas · NumPy · Matplotlib · joblib

## Run it

```bash
pip install -r requirements.txt
# place Health_care_data.csv in the repo root, then open the notebook and Run All
jupyter notebook hospital_length_of_stay_prediction.ipynb
```

**View with outputs (no setup):**
[Open in nbviewer](https://nbviewer.org/github/Jainishcodee/hospital-length-of-stay-prediction/blob/main/hospital_length_of_stay_prediction.ipynb)

---
*Built as a hands-on machine-learning practical. Dataset not included.*
