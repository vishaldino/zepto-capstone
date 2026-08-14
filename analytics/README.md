# Module 2 — Analytics Pipeline

## Overview

This module loads the Titanic dataset once through `sns.load_dataset("titanic")`, saves that raw DataFrame as `titanic.csv`, cleans the data according to the required missing-value threshold rule, performs EDA, and continues from the resulting `titanic_cleaned.csv` into the modeling pipeline.

## Files

- `01_eda.py` — single Titanic load, profiling, cleaning, EDA, charts, and standardization sanity check.
- `02_modeling.py` — stratified split, train-only preprocessing, three classifiers, imbalance comparison, GridSearchCV/OOB, regression, and complete saved pipeline.
- `titanic.csv` — committed raw offline fallback produced from the single loaded Titanic DataFrame.
- `titanic_cleaned.csv` — cleaned dataset consumed by `02_modeling.py`.
- `charts/` — required EDA/modeling charts.
- `classifier_comparison.csv` — classifier metrics.
- `imbalance_comparison.csv` — baseline vs class-weight vs actual SMOTE comparison.
- `model_comparison.json` — classification and regression metric groups.
- `best_pipeline.joblib` — complete fitted preprocessing + estimator pipeline.
- `eda_output.log`, `modeling_output.log` — captured execution output.

## Part A — Profiling, cleaning, and EDA

The final verified Titanic dataset contains 891 rows and 15 columns.

### Missing-value percentages

- `deck`: 77.22%
- `age`: 19.87%
- `embarked`: 0.22%
- `embark_town`: 0.22%

### Cleaning decisions

- `deck` (77.22%, above 30%) is encoded as an explicit `Unknown` category because imputing almost four-fifths of the column would be unreliable and dropping it would discard a large amount of potentially useful information.
- `age` (19.87%, between 5% and 30%) is median-imputed. The measured median before imputation was 28.00.
- `embarked` (0.22%, under 5%) is handled by dropping rows with missing values.
- `embark_town` (0.22%, under 5%) is also handled under the under-5% rule; after the `embarked` row removal there are no additional rows to remove.

### Univariate results

Using the IQR rule:

- `age`: 65 outliers, bounds [2.50, 54.50]
- `fare`: 114 outliers, bounds [-26.76, 65.66]

For `fare`:

- mean = 32.10
- median = 14.45
- mode = 8.05

Because mean > median > mode, the fare distribution is right-skewed.

### Bivariate results

Survival rate by sex:

- male = 18.89%
- female = 74.04%

Survival rate by class:

- 1st class = 62.62%
- 2nd class = 47.28%
- 3rd class = 24.24%

Survival rate by sex and class:

- male, 1st = 36.89%
- male, 2nd = 15.74%
- male, 3rd = 13.54%
- female, 1st = 96.74%
- female, 2nd = 92.11%
- female, 3rd = 50.00%

The correlation matrix uses exactly these six columns:

`survived`, `pclass`, `age`, `sibsp`, `parch`, `fare`

The boolean-derived columns `adult_male` and `alone` are excluded.

The two strongest absolute off-diagonal correlations in the cleaned data are:

1. `pclass` ↔ `fare`: -0.548
2. `sibsp` ↔ `parch`: 0.415

The first reflects the strong relationship between passenger class and fare. The second reflects that passengers traveling with siblings/spouses often also traveled with parents/children, so family-group size variables move together.

### Multivariate data story

Four distinct charts are included in `charts/`, each with interpretation in this README/notebook workflow:

1. `story_1_survival_by_class_sex.png` — survival is substantially higher for women across every class, while class also changes survival outcomes.
2. `story_2_age_by_survival.png` — survivors and non-survivors have different age distributions, with children visible among survivors.
3. `story_3_age_vs_fare_survival.png` — higher-fare passengers are more concentrated among survivors, reinforcing the relationship between fare/class and survival.
4. `story_4_survival_by_embarked.png` — survival varies by embarkation port, which is partly explained by differences in passenger class composition.

### Standardization sanity check

Before z-scoring:

- age mean = 29.32, std = 12.98
- fare mean = 32.10, std = 49.70

After z-scoring both columns, their means are approximately 0 and standard deviations are 1.00. This is an EDA sanity check only and does not feed the modeling pipeline.

## Part B — Predictive modeling

### Train/test split

A stratified 80/20 split is used before preprocessing. The target is imbalanced (approximately 38.25% survived), so stratification preserves the class proportions in both train and test sets.

### Preprocessing

A `ColumnTransformer` inside a scikit-learn `Pipeline` performs:

- median imputation + `StandardScaler` for numeric features
- most-frequent imputation + one-hot encoding for categorical features

The preprocessing is fitted only on the training split and then applied to the test split through the fitted pipeline.

### Classifier comparison

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.781 | 0.754 | 0.632 | 0.688 | 0.826 |
| Decision Tree | 0.815 | 0.787 | 0.706 | 0.744 | 0.821 |
| Random Forest | 0.803 | 0.780 | 0.676 | 0.724 | 0.823 |

The decision tree has the strongest accuracy/F1 in this run, while logistic regression has the highest ROC-AUC.

### Imbalance comparison

Actual `imblearn.over_sampling.SMOTE` is applied only to the training fold after the training-only preprocessing transform.

| Strategy | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.803 | 0.780 | 0.676 | 0.724 | 0.823 |
| `class_weight='balanced'` | 0.809 | 0.783 | 0.691 | 0.734 | 0.819 |
| SMOTE (train fold only) | 0.787 | 0.734 | 0.691 | 0.712 | 0.822 |

`class_weight='balanced'` gives the best F1 in this run. SMOTE improves recall compared with the baseline but does not produce the best overall F1 here.

### Hyperparameter tuning

`GridSearchCV` tunes Random Forest over `n_estimators`, `max_depth`, and `max_features`.

Best parameters:

```text
max_depth = 5
max_features = sqrt
n_estimators = 100
```

Best estimator OOB score = **0.8073**.

### Regression side-task

Fare is predicted from the other available features using multivariate linear regression.

- MAE = 21.14
- RMSE = 41.75
- R² = 0.347
- Adjusted R² = 0.324

The residual spread ratio between the high- and low-predicted-fare halves is approximately 4.32, so the residual plot shows clear signs of heteroscedasticity: errors become substantially more spread out for higher predicted fares.

### Final recommendation

**Deploy Logistic Regression.** It has the highest ROC-AUC (0.826), slightly above Random Forest (0.823) and Decision Tree (0.821), giving the strongest threshold-independent ranking performance in this run. The Decision Tree has higher accuracy and F1, so the choice is a deliberate trade-off favoring the strongest AUC and a simpler, more interpretable model for a stakeholder-facing risk workflow. Classification metrics and regression metrics are reported as separate metric groups and are not treated as directly comparable numbers.

`best_pipeline.joblib` is the complete fitted Logistic Regression pipeline, including preprocessing and estimator. It is reloaded with `joblib.load` and verified to produce the same prediction as the in-memory pipeline on a raw test row.

## Install / run

From `/analytics`:

```bash
pip install -r ../requirements.txt
python 01_eda.py
python 02_modeling.py
```

The first command requires internet access if the seaborn Titanic dataset is not already cached. The committed `titanic.csv` remains the offline grading fallback after the single raw load.
