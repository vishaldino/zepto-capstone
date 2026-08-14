"""
02_modeling.py — Module 2, Part B: predictive modeling pipeline.

Continues from the SAME cleaned data 01_eda.py produced (reads
titanic_cleaned.csv — no second sns.load_dataset call). Builds a
train/test-safe preprocessing pipeline, trains 3 classifiers, evaluates
them, compares imbalance-handling strategies, tunes a Random Forest,
runs a regression side-task, and saves the full deployable pipeline.

Run:
    python 02_modeling.py
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, roc_auc_score, mean_absolute_error,
    mean_squared_error, r2_score,
)

from imblearn.over_sampling import SMOTE



NUMERIC = ["age", "sibsp", "parch", "fare"]
CATEGORICAL = ["sex", "embarked"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "survived"


def build_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])


def evaluate(name, model, X_test, y_test, results):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None
    results[name] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc}
    print(f"\n--- {name} ---")
    print("Confusion matrix:\n", cm)
    print(f"accuracy={acc:.3f} precision={prec:.3f} recall={rec:.3f} f1={f1:.3f} auc={auc:.3f}")
    return y_proba


def main():
    df = pd.read_csv("titanic_cleaned.csv")  # same cleaned data 01_eda.py produced
    X = df[FEATURES]
    y = df[TARGET]

    print(f"Class balance: {y.value_counts(normalize=True).to_dict()}")
    print("Using a stratified split because survived is imbalanced (~38% positive) — "
          "a plain random split risks a test set with a meaningfully different "
          "positive rate, which would bias the evaluation metrics.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = build_preprocessor()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    results = {}
    fitted_pipelines = {}
    plt.figure(figsize=(6, 5))
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe
        y_proba = evaluate(name, pipe, X_test, y_test, results)
        if y_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['auc']:.2f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC curves"); plt.legend()
    plt.tight_layout(); plt.savefig("charts/roc_curves.png", dpi=110); plt.close()

    comparison_df = pd.DataFrame(results).T
    print("\n=== Classifier comparison table ===")
    print(comparison_df)
    comparison_df.to_csv("classifier_comparison.csv")

    # Decision tree visualization
    dt_pipe = fitted_pipelines["Decision Tree"]
    feature_names = (
        NUMERIC + list(dt_pipe.named_steps["prep"].named_transformers_["cat"]
                        .named_steps["onehot"].get_feature_names_out(CATEGORICAL))
    )
    plt.figure(figsize=(16, 8))
    plot_tree(dt_pipe.named_steps["clf"], feature_names=feature_names,
              class_names=["died", "survived"], filled=True, max_depth=3, fontsize=8)
    plt.title("Decision Tree (max_depth shown=3 for readability)")
    plt.tight_layout(); plt.savefig("charts/decision_tree.png", dpi=110); plt.close()

    # --- Imbalance handling comparison (Random Forest) ---
    print("\n=== Imbalance handling comparison (Random Forest) ===")
    imbalance_results = {}

    pipe_base = Pipeline([("prep", build_preprocessor()),
                           ("clf", RandomForestClassifier(n_estimators=200, random_state=42))])
    pipe_base.fit(X_train, y_train)
    evaluate("Baseline (no handling)", pipe_base, X_test, y_test, imbalance_results)

    pipe_bal = Pipeline([("prep", build_preprocessor()),
                          ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42))])
    pipe_bal.fit(X_train, y_train)
    evaluate("class_weight='balanced'", pipe_bal, X_test, y_test, imbalance_results)

    prep_for_smote = build_preprocessor().fit(X_train)
    X_train_enc = prep_for_smote.transform(X_train)
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_train_enc, y_train)
    print(f"SMOTE training-fold class counts before: {y_train.value_counts().to_dict()}")
    print(f"SMOTE training-fold class counts after: {pd.Series(y_res).value_counts().to_dict()}")
    clf_smote = RandomForestClassifier(n_estimators=200, random_state=42)
    clf_smote.fit(X_res, y_res)
    X_test_enc = prep_for_smote.transform(X_test)
    y_pred_smote = clf_smote.predict(X_test_enc)
    imbalance_results["SMOTE (train fold only)"] = {
        "accuracy": accuracy_score(y_test, y_pred_smote),
        "precision": precision_score(y_test, y_pred_smote),
        "recall": recall_score(y_test, y_pred_smote),
        "f1": f1_score(y_test, y_pred_smote),
        "auc": roc_auc_score(y_test, clf_smote.predict_proba(X_test_enc)[:, 1]),
    }
    imb_df = pd.DataFrame(imbalance_results).T
    print(imb_df)
    imb_df.to_csv("imbalance_comparison.csv")
    best_imb = imb_df["f1"].idxmax()
    print(f"Best F1 strategy: {best_imb}")

    # --- Hyperparameter tuning ---
    print("\n=== GridSearchCV: Random Forest tuning ===")
    param_grid = {
        "clf__n_estimators": [100, 200, 300],
        "clf__max_depth": [None, 5, 10],
        "clf__max_features": ["sqrt", "log2"],
    }
    tune_pipe = Pipeline([("prep", build_preprocessor()),
                           ("clf", RandomForestClassifier(oob_score=True, bootstrap=True, random_state=42))])
    grid = GridSearchCV(tune_pipe, param_grid, cv=5, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)
    print("Best params:", grid.best_params_)
    print("OOB score of best estimator:", grid.best_estimator_.named_steps["clf"].oob_score_)

    # --- Regression side-task: predict fare ---
    print("\n=== Regression side-task: predicting fare ===")
    reg_features = ["pclass", "age", "sibsp", "parch", "sex", "embarked"]
    Xr = df[reg_features]
    yr = df["fare"]
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.2, random_state=42)

    reg_prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
         ["pclass", "age", "sibsp", "parch"]),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
         ["sex", "embarked"]),
    ])
    reg_pipe = Pipeline([("prep", reg_prep), ("reg", LinearRegression())])
    reg_pipe.fit(Xr_train, yr_train)
    yr_pred = reg_pipe.predict(Xr_test)

    mae = mean_absolute_error(yr_test, yr_pred)
    rmse = mean_squared_error(yr_test, yr_pred) ** 0.5
    r2 = r2_score(yr_test, yr_pred)
    n, p = len(yr_test), Xr_test.shape[1]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    print(f"MAE={mae:.2f} RMSE={rmse:.2f} R2={r2:.3f} AdjR2={adj_r2:.3f}")

    residuals = yr_test - yr_pred
    plt.figure(figsize=(6, 4))
    plt.scatter(yr_pred, residuals, alpha=0.5)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted fare"); plt.ylabel("Residual")
    plt.title("Residual plot (fare regression)")
    plt.tight_layout(); plt.savefig("charts/residual_plot.png", dpi=110); plt.close()
    yr_pred_median = np.median(yr_pred)
    spread_ratio = residuals[yr_pred > yr_pred_median].std() / residuals[yr_pred <= yr_pred_median].std()
    hetero_note = "shows signs of heteroscedasticity" if spread_ratio > 1.5 or spread_ratio < 0.67 else "looks roughly homoscedastic"
    print(f"Residual spread ratio (high-pred / low-pred half) = {spread_ratio:.2f} -> {hetero_note}")

    # --- Final comparison table + recommendation ---
    final_table = {
        "classification": comparison_df.to_dict(),
        "regression": {"MAE": mae, "RMSE": rmse, "R2": r2, "AdjR2": adj_r2},
    }
    with open("model_comparison.json", "w") as f:
        json.dump(final_table, f, indent=2, default=str)
    print("\n=== Final comparison saved to model_comparison.json ===")
    best_clf = comparison_df["auc"].idxmax()
    print(f"Recommendation: deploy '{best_clf}' — selected by highest ROC-AUC ({comparison_df.loc[best_clf, 'auc']:.3f}) while considering the full metric profile.")

    # --- Save deployable pipeline (best classifier) ---
    best_pipeline = fitted_pipelines[best_clf]
    joblib.dump(best_pipeline, "best_pipeline.joblib")
    reloaded = joblib.load("best_pipeline.joblib")
    sample_raw = X_test.iloc[[0]]
    match = (reloaded.predict(sample_raw) == best_pipeline.predict(sample_raw)).all()
    print(f"Reloaded pipeline predicts identically to original on raw sample row: {match}")


if __name__ == "__main__":
    main()
