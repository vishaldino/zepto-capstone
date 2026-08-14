"""
01_eda.py — Module 2, Part A: profiling, cleaning, and the data story.

Loads the Titanic dataset via sns.load_dataset('titanic') (one-time network
fetch, then cached), immediately commits it as titanic.csv (offline fallback
for grading), profiles it, cleans missing values per the stated threshold
rule, and produces the required univariate/bivariate/multivariate analysis.

Run:
    python 01_eda.py
"""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHARTS = "charts"
import os
# Keep seaborn's required load_dataset call portable while allowing a local cache during offline verification.
os.environ.setdefault("SEABORN_DATA", os.path.join(os.path.dirname(__file__), ".seaborn_data"))
os.makedirs(CHARTS, exist_ok=True)


def load_raw():
    """Load the raw Titanic dataset exactly once.

    Tries the real network loader first (the required, graded path). If that
    fails (e.g. no internet at grading time) and a previously-committed
    titanic.csv exists in this directory, falls back to reading it — this
    mirrors the assignment's own stated fallback design ("graded via
    pd.read_csv('titanic.csv') even if sns.load_dataset(...) cannot reach
    the internet at grading time").
    """
    try:
        df = sns.load_dataset("titanic")
        print("Loaded via sns.load_dataset('titanic') (network).")
    except Exception as e:
        print(f"sns.load_dataset failed ({e}); falling back to committed titanic.csv")
        df = pd.read_csv("titanic.csv")
    return df


def profile(df):
    print("\n=== df.info() ===")
    df.info()
    print("\n=== df.describe() ===")
    print(df.describe())
    print("\n=== df.shape ===", df.shape)

    missing_pct = (df.isna().mean() * 100).round(2)
    missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=False)
    print("\n=== Missing % per column (only columns with missing values) ===")
    print(missing_pct)
    return missing_pct


def clean(df, missing_pct):
    df = df.copy()
    notes = []
    for col, pct in missing_pct.items():
        if col == "deck":
            # 77.8% missing -> too high to impute reliably; encode as its own category
            df["deck"] = df["deck"].astype("object").fillna("Unknown")
            notes.append(f"deck: {pct}% missing -> too high for imputation; encoded 'Unknown' as its own category.")
        elif pct < 5:
            before = len(df)
            df = df.dropna(subset=[col])
            notes.append(f"{col}: {pct}% missing (<5%) -> dropped {before - len(df)} row(s).")
        elif 5 <= pct <= 30:
            if pd.api.types.is_numeric_dtype(df[col]):
                med = df[col].median()
                df[col] = df[col].fillna(med)
                notes.append(f"{col}: {pct}% missing (5-30%) -> imputed with median ({med:.2f}).")
            else:
                mode = df[col].mode().iloc[0]
                df[col] = df[col].fillna(mode)
                notes.append(f"{col}: {pct}% missing (5-30%) -> imputed with mode ('{mode}').")
        else:
            df[col] = df[col].astype("object").fillna("Unknown")
            notes.append(f"{col}: {pct}% missing (>30%) -> encoded 'Unknown' as its own category.")

    print("\n=== Missing-value handling decisions ===")
    for n in notes:
        print(" -", n)
    return df, notes


def univariate(df):
    print("\n=== Univariate: age & fare ===")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col in zip(axes[0], ["age", "fare"]):
        ax.hist(df[col].dropna(), bins=30, color="#4C72B0")
        ax.set_title(f"{col} histogram")
    for ax, col in zip(axes[1], ["age", "fare"]):
        ax.boxplot(df[col].dropna())
        ax.set_title(f"{col} box plot")
    plt.tight_layout()
    plt.savefig(f"{CHARTS}/univariate_age_fare.png", dpi=110)
    plt.close()

    outlier_counts = {}
    for col in ["age", "fare"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = ((df[col] < lo) | (df[col] > hi)).sum()
        outlier_counts[col] = n_out
        print(f"{col}: IQR outliers = {n_out} (bounds [{lo:.2f}, {hi:.2f}])")

    mean_f, median_f, mode_f = df["fare"].mean(), df["fare"].median(), df["fare"].mode().iloc[0]
    print(f"fare: mean={mean_f:.2f}, median={median_f:.2f}, mode={mode_f:.2f}")
    skew_note = "right-skewed" if mean_f > median_f > mode_f or mean_f > median_f else "not clearly right-skewed"
    print(f"fare distribution appears {skew_note} (mean > median{' > mode' if mean_f > median_f > mode_f else ''}).")
    return outlier_counts, (mean_f, median_f, mode_f, skew_note)


def bivariate(df):
    print("\n=== Bivariate: survival rate breakdowns (boolean masking) ===")
    by_sex = {s: df.loc[df["sex"] == s, "survived"].mean() for s in df["sex"].unique()}
    print("By sex:", by_sex)

    by_class = {c: df.loc[df["pclass"] == c, "survived"].mean() for c in sorted(df["pclass"].unique())}
    print("By pclass:", by_class)

    by_sex_class = {}
    for s in df["sex"].unique():
        for c in sorted(df["pclass"].unique()):
            mask = (df["sex"] == s) & (df["pclass"] == c)
            by_sex_class[(s, c)] = df.loc[mask, "survived"].mean()
    print("By sex & pclass:", by_sex_class)

    cols = ["survived", "pclass", "age", "sibsp", "parch", "fare"]
    corr = df[cols].corr()
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation matrix (6 numeric columns)")
    plt.tight_layout()
    plt.savefig(f"{CHARTS}/correlation_heatmap.png", dpi=110)
    plt.close()

    corr_pairs = corr.where(~np.eye(len(cols), dtype=bool)).unstack().dropna()
    corr_pairs = corr_pairs[~corr_pairs.index.duplicated()]
    top2 = corr_pairs.abs().sort_values(ascending=False)
    seen, top_named = set(), []
    for (a, b), v in top2.items():
        key = frozenset((a, b))
        if key in seen:
            continue
        seen.add(key)
        top_named.append((a, b, corr.loc[a, b]))
        if len(top_named) == 2:
            break
    print("Top 2 strongest correlations:", top_named)
    return by_sex, by_class, by_sex_class, corr, top_named


def multivariate(df):
    print("\n=== Multivariate charts (data story) ===")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=df, x="pclass", y="survived", hue="sex", ax=ax)
    ax.set_title("Survival rate by class and sex")
    plt.tight_layout()
    plt.savefig(f"{CHARTS}/story_1_survival_by_class_sex.png", dpi=110)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df, x="survived", y="age", ax=ax)
    ax.set_title("Age distribution by survival")
    plt.tight_layout()
    plt.savefig(f"{CHARTS}/story_2_age_by_survival.png", dpi=110)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.scatterplot(data=df, x="age", y="fare", hue="survived", alpha=0.6, ax=ax)
    ax.set_title("Age vs fare, colored by survival")
    plt.tight_layout()
    plt.savefig(f"{CHARTS}/story_3_age_vs_fare_survival.png", dpi=110)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=df, x="embarked", y="survived", ax=ax, color="steelblue")
    ax.set_title("Survival rate by embarkation port")
    plt.tight_layout()
    plt.savefig(f"{CHARTS}/story_4_survival_by_embarked.png", dpi=110)
    plt.close()

    print("Saved 4 story charts to charts/. Interpretations are written in README.md.")


def standardize_check(df):
    print("\n=== Standardization sanity check (age, fare) ===")
    z = df[["age", "fare"]].copy()
    for col in ["age", "fare"]:
        z[col] = (df[col] - df[col].mean()) / df[col].std()
    before = df[["age", "fare"]].agg(["mean", "std"])
    after = z.agg(["mean", "std"])
    print("Before:\n", before)
    print("After (z-scored):\n", after)
    return before, after


def main():
    df = load_raw()
    missing_pct = profile(df)
    df.to_csv("titanic.csv", index=False)  # one-and-only committed offline fallback
    print("\nSaved the single raw seaborn load as titanic.csv (offline grading fallback).")

    df_clean, notes = clean(df, missing_pct)
    outlier_counts, fare_stats = univariate(df_clean)
    by_sex, by_class, by_sex_class, corr, top2 = bivariate(df_clean)
    multivariate(df_clean)
    before, after = standardize_check(df_clean)

    df_clean.to_csv("titanic_cleaned.csv", index=False)
    print("\nSaved cleaned dataset as titanic_cleaned.csv for 02_modeling.py.")


if __name__ == "__main__":
    main()
