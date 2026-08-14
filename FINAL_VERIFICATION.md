# Final Verification Checklist

The source code and offline-verifiable artifacts have been cleaned and updated. Two environment-dependent checks still need to be run on the submission machine because this execution environment cannot resolve external package/site dependencies for those steps.

## Module 1 — Data Pipeline

Run from `data_pipeline/`:

```bash
python scrape_books.py
python clean_load.py
python queries.py
```

Confirm:

- `raw_books.csv` has at least 60 rows.
- It contains at least 3 categories.
- `price_inr = price_gbp * 105.50`.
- `query_outputs.txt` contains the six required SQL demonstrations and the side-by-side SQL JOIN / `pd.merge` comparison ending in `True`.

The current code was checked end-to-end against the existing local test data, but the final live scrape could not be executed in this environment because DNS/network access to `books.toscrape.com` is unavailable.

## Module 2 — Analytics

Run from `analytics/`:

```bash
python 01_eda.py
python 02_modeling.py
```

The exact Seaborn Titanic source data has been used to regenerate the committed `titanic.csv`, EDA artifacts, model metrics, actual SMOTE comparison, OOB result, regression metrics, and `best_pipeline.joblib`.

The verified final recommendation is Logistic Regression based on the highest ROC-AUC (0.826). The saved pipeline and README are consistent with that choice.

## Module 3 — Support Assistant

Install:

```bash
cd support_assistant
pip install -r requirements.txt
```

Then:

```bash
python ingest.py
uvicorn main:app --host 0.0.0.0 --port 7860
```

In another terminal:

```bash
curl -X POST http://localhost:7860/ask -H "Content-Type: application/json" -d "{\"query\": \"What is your return policy?\"}"
curl -X POST http://localhost:7860/ask -H "Content-Type: application/json" -d "{\"query\": \"Tell me a joke\"}"
```

Paste the actual JSON responses into `support_assistant/README.md`.

Then verify Docker:

```bash
docker build -t zepto-support .
docker run -p 7860:7860 zepto-support
```

The current environment does not have ChromaDB, sentence-transformers, or LangGraph installed and Docker is unavailable, so these steps are intentionally not represented as verified here.

## Git

Verify the real repository history:

```bash
git log --oneline --graph --all
```

The repository must show a feature branch with at least two commits and a merge back into `main`.
