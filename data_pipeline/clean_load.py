"""
clean_load.py
--------------
Reads raw_books.csv (produced by scrape_books.py), cleans/types every field,
converts GBP->INR at the fixed project rate, and loads the result into a
normalized two-table SQLite schema (categories <-> books, PK/FK).

Fixed conversion rate (project-defined constant, not a live rate):
    1 GBP = 105.50 INR

Cleaning / error-handling policy (stated + justified):
    Rows where price or star_rating cannot be parsed into a valid
    price_gbp / rating are DROPPED rather than median-imputed. Rationale:
    a missing price or rating on a catalog listing is a sign the row itself
    is broken/incomplete (e.g. "£N/A", "Zero" stars), and for a pricing
    benchmark use case, imputing a fake price risks silently distorting the
    price comparison the whole module exists to support. Availability text
    that fails to parse a stock count is instead treated conservatively as
    in_stock = False (median imputation doesn't apply to a boolean column).

Run:
    python clean_load.py
"""
import re
import sqlite3
import pandas as pd

GBP_TO_INR = 105.50
RATING_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}


def parse_price(raw):
    if not isinstance(raw, str):
        return None
    m = re.search(r"(\d+(\.\d+)?)", raw)
    return float(m.group(1)) if m else None


def parse_rating(raw):
    return RATING_MAP.get(raw)  # None if not a recognized One..Five word


def parse_in_stock(raw):
    if not isinstance(raw, str) or raw.strip() == "":
        return False
    return "in stock" in raw.lower()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["price_gbp"] = df["price"].apply(parse_price)
    df["rating"] = df["star_rating"].apply(parse_rating)
    df["in_stock"] = df["availability"].apply(parse_in_stock)

    before = len(df)
    # Policy: drop rows where price or rating failed to parse (see module docstring)
    df = df.dropna(subset=["price_gbp", "rating"])
    dropped = before - len(df)
    print(f"Dropped {dropped} unparseable row(s) out of {before} raw rows.")

    df["rating"] = df["rating"].astype(int)
    df["price_inr"] = (df["price_gbp"] * GBP_TO_INR).round(2)

    return df[["title", "price_gbp", "price_inr", "rating", "in_stock", "category"]]


def load_to_sqlite(df: pd.DataFrame, db_path="zepto_books.db"):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        DROP TABLE IF EXISTS books;
        DROP TABLE IF EXISTS categories;

        CREATE TABLE categories (
            category_id INTEGER PRIMARY KEY AUTOINCREMENT,
            category_name TEXT UNIQUE NOT NULL
        );

        CREATE TABLE books (
            book_id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            price_gbp REAL NOT NULL,
            price_inr REAL NOT NULL,
            rating INTEGER NOT NULL,
            in_stock INTEGER NOT NULL,
            category_id INTEGER NOT NULL REFERENCES categories(category_id)
        );
        """
    )

    categories = sorted(df["category"].unique())
    cur.executemany(
        "INSERT INTO categories (category_name) VALUES (?)", [(c,) for c in categories]
    )
    conn.commit()

    cat_id_map = dict(cur.execute("SELECT category_name, category_id FROM categories").fetchall())

    book_rows = [
        (r.title, r.price_gbp, r.price_inr, r.rating, int(r.in_stock), cat_id_map[r.category])
        for r in df.itertuples()
    ]
    cur.executemany(
        """INSERT INTO books (title, price_gbp, price_inr, rating, in_stock, category_id)
           VALUES (?, ?, ?, ?, ?, ?)""",
        book_rows,
    )
    conn.commit()
    conn.close()
    print(f"Loaded {len(df)} books across {len(categories)} categories into {db_path}")


def main():
    raw = pd.read_csv("raw_books.csv")
    cleaned = clean(raw)
    cleaned.to_csv("cleaned_books.csv", index=False)
    load_to_sqlite(cleaned)
    print("\nSample of cleaned data:")
    print(cleaned.head())


if __name__ == "__main__":
    main()
