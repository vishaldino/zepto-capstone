# Module 1 — Data Pipeline

## Overview

This module scrapes `books.toscrape.com` using `requests` and `BeautifulSoup`, cleans the catalog fields, converts GBP prices using the required fixed project baseline, loads the cleaned data into normalized SQLite tables, and validates SQL results with pandas.

The scraper targets five categories: Travel, Mystery, Historical Fiction, Classics, and Poetry. The rubric requires at least 60 books across at least three categories; the scraper follows category pagination until each selected category is exhausted.

## Fixed currency conversion

The required project-defined baseline is:

**1 GBP = 105.50 INR**

No live currency lookup is used. `price_inr` is calculated only from this constant.

## Files

- `scrape_books.py` — live `requests` + BeautifulSoup scraper
- `clean_load.py` — cleaning, type conversion, SQLite schema, and load
- `queries.py` — required SQL queries plus pandas validation
- `raw_books.csv` — raw scrape artifact
- `cleaned_books.csv` — cleaned/enriched artifact
- `zepto_books.db` — normalized SQLite database
- `query_outputs.txt` — executed query output and SQL-vs-pandas JOIN comparison

## Schema

```text
categories(
    category_id INTEGER PRIMARY KEY,
    category_name TEXT UNIQUE
)

books(
    book_id INTEGER PRIMARY KEY,
    title TEXT,
    price_gbp REAL,
    price_inr REAL,
    rating INTEGER,
    in_stock INTEGER,
    category_id INTEGER REFERENCES categories(category_id)
)
```

## Cleaning decisions

- `price_gbp`: removes `£` and converts to float.
- `rating`: maps `One`–`Five` to integers 1–5.
- `in_stock`: parses availability text as a boolean.
- If numeric price/rating parsing fails, the affected row is dropped rather than assigned a fabricated catalog value. This is appropriate for a pricing benchmark because an invented price or rating could distort downstream comparisons. The decision is documented in `clean_load.py`.
- `price_inr` is always calculated as `price_gbp * 105.50`.

## SQL coverage

`queries.py` contains six demonstrations:

1. `SELECT` + `WHERE`
2. `ORDER BY` + `LIMIT`
3. `DISTINCT`
4. `IN` + `BETWEEN`
5. `JOIN` with a window function
6. pandas reproduction/validation of the JOIN

At least two SQL results are loaded using `pd.read_sql`. The JOIN is independently reproduced with `pd.merge` on in-memory DataFrames. The output contains an explicit side-by-side comparison and a final `True` equivalence check.

## Install / run

From `/data_pipeline`:

```bash
pip install -r ../requirements.txt
python scrape_books.py
python clean_load.py
python queries.py
```

The first command requires internet access to `books.toscrape.com`.
