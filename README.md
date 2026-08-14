# Zepto Data & AI Platform — BTech AI/ML Capstone

This repository contains three connected modules implementing a catalog data pipeline, an analytics/modeling pipeline, and a grounded customer-support assistant.

## Modules

1. **`/data_pipeline` (25 marks)** — scrape book catalog data with `requests` + BeautifulSoup, clean and convert prices, normalize into SQLite, run SQL, and validate the JOIN with pandas.
2. **`/analytics` (50 marks)** — load Titanic once with Seaborn, profile and clean it, perform EDA, build leakage-safe classifiers, compare imbalance strategies including actual SMOTE, tune Random Forest, run the regression side-task, and save a complete deployable pipeline.
3. **`/support_assistant` (25 marks)** — embed an eight-document Zepto policy corpus, retrieve grounded context with ChromaDB, route queries with LangGraph, validate structured Pydantic output, and expose the service through FastAPI and Docker.

## Requirements

### Root modules

```bash
pip install -r requirements.txt
```

### Support Assistant

```bash
cd support_assistant
pip install -r requirements.txt
```

## Module 1 — Data Pipeline

```bash
cd data_pipeline
python scrape_books.py
python clean_load.py
python queries.py
```

The scraper uses the live `books.toscrape.com` site and targets five categories: Travel, Mystery, Historical Fiction, Classics, and Poetry. The final dataset must contain at least 60 books across at least three categories.

The required currency baseline is exactly:

**1 GBP = 105.50 INR**

No external currency API is required.

The SQLite database contains a normalized `categories` table and `books` table linked by a primary-key/foreign-key relationship. `queries.py` logs the required SQL queries and performs the SQL JOIN vs `pd.merge()` comparison.

## Module 2 — Analytics

From `/analytics`:

```bash
python 01_eda.py
python 02_modeling.py
```

`01_eda.py` performs the single raw Titanic load with `sns.load_dataset("titanic")`, saves the raw DataFrame to `titanic.csv`, applies the required missing-value threshold decisions, and produces the EDA artifacts.

`02_modeling.py` reads `titanic_cleaned.csv`, performs the stratified train/test split before preprocessing, uses train-only `ColumnTransformer` preprocessing, trains Logistic Regression/Decision Tree/Random Forest, evaluates the full metric suite, runs the actual `imblearn` SMOTE comparison on the training fold only, tunes Random Forest with OOB enabled, completes the fare regression task, and saves the complete selected pipeline to `best_pipeline.joblib`.

The current verified model artifacts select **Logistic Regression** as the final deployment recommendation because it has the highest ROC-AUC in the verified run.

## Module 3 — Support Assistant

From `/support_assistant`:

```bash
python ingest.py
uvicorn main:app --host 0.0.0.0 --port 7860
```

The graded baseline leaves `MOCK_LLM` unset or at `1`. This mode performs deterministic keyword routing, real local embedding/retrieval, and deterministic structured responses without requiring an LLM API key.

The pipeline is:

```text
ingestion
   ↓
embedding (all-MiniLM-L6-v2)
   ↓
ChromaDB retrieval
   ↓
LangGraph routing
   ↓
mock generation / optional real LLM generation
   ↓
Pydantic response
   ↓
FastAPI /ask
```

Before submission, run the two example `/ask` calls in `support_assistant/README.md` and record their actual JSON responses. Also build and run the Dockerfile locally.

## Submission cleanup

Do not include development-only stand-in or dry-run helpers. The final repository should contain the real source scripts, committed fallback/artifact files required by the rubric, executed outputs, charts/model artifacts, and module READMEs.

## Git requirement

The repository-level history must show a real feature branch, at least two commits, and a merge back into `main`. Do not fabricate history.

Verify with:

```bash
git log --oneline --graph --all
```

A valid history should visibly contain a feature branch with at least two commits followed by a merge into `main`.
