"""
queries.py
----------
Runs >=5 SQL queries against zepto_books.db covering SELECT/WHERE, ORDER BY,
LIMIT, DISTINCT, IN/BETWEEN, and a JOIN. Prints each query + its output to
stdout AND to query_outputs.txt. Then reads two of the queries back with
pd.read_sql, and reproduces the join query with pd.merge on in-memory
DataFrames (no SQL) to show both approaches agree.

Run:
    python queries.py
"""

import sqlite3
import pandas as pd

DB = "zepto_books.db"


def run_and_log(cur, log, label, sql):
    log.append(f"\n--- {label} ---\n{sql.strip()}\n")
    cur.execute(sql)

    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()

    log.append(" | ".join(cols))

    for r in rows:
        log.append(" | ".join(str(x) for x in r))

    return rows


def main():
    conn = sqlite3.connect(DB)
    cur = conn.cursor()
    log = []

    # ============================================================
    # Q1: SELECT / WHERE
    # ============================================================
    q1 = """
        SELECT title, price_inr, rating
        FROM books
        WHERE in_stock = 1;
    """

    run_and_log(
        cur,
        log,
        "Q1: SELECT/WHERE - in-stock books",
        q1
    )

    # ============================================================
    # Q2: ORDER BY + LIMIT
    # ============================================================
    q2 = """
        SELECT title, price_inr
        FROM books
        ORDER BY price_inr DESC
        LIMIT 5;
    """

    run_and_log(
        cur,
        log,
        "Q2: ORDER BY/LIMIT - 5 most expensive books",
        q2
    )

    # ============================================================
    # Q3: DISTINCT
    # ============================================================
    q3 = """
        SELECT DISTINCT category_name
        FROM categories;
    """

    run_and_log(
        cur,
        log,
        "Q3: DISTINCT - category list",
        q3
    )

    # ============================================================
    # Q4: IN / BETWEEN
    # ============================================================
    q4 = """
        SELECT title, rating, price_inr
        FROM books
        WHERE rating IN (4, 5)
          AND price_inr BETWEEN 1000 AND 4000;
    """

    run_and_log(
        cur,
        log,
        "Q4: IN/BETWEEN - highly rated, mid-price books",
        q4
    )

    # ============================================================
    # Q5: JOIN
    # Top 3 rated books per category
    # ============================================================
    q5 = """
        SELECT category_name, title, rating, price_inr
        FROM (
            SELECT
                c.category_name AS category_name,
                b.title AS title,
                b.rating AS rating,
                b.price_inr AS price_inr,
                ROW_NUMBER() OVER (
                    PARTITION BY c.category_name
                    ORDER BY b.rating DESC, b.price_inr DESC
                ) AS rn
            FROM books b
            JOIN categories c
                ON b.category_id = c.category_id
        )
        WHERE rn <= 3
        ORDER BY category_name, rn;
    """

    join_rows = run_and_log(
        cur,
        log,
        "Q5: JOIN - top 3 rated books per category",
        q5
    )

    # ============================================================
    # Save SQL query outputs
    # ============================================================
    with open(
        "query_outputs.txt",
        "w",
        encoding="utf-8"
    ) as f:
        f.write("\n".join(log))

    print("\n".join(log))

    # ============================================================
    # Pandas reproduction
    # ============================================================
    print("\n=== pd.read_sql for Q1 and Q3 ===")

    df_q1 = pd.read_sql(q1, conn)
    df_q3 = pd.read_sql(q3, conn)

    print("\nQ1 using pd.read_sql:")
    print(df_q1.head())

    print("\nQ3 using pd.read_sql:")
    print(df_q3)

    # ============================================================
    # JOIN comparison: pd.read_sql vs pd.merge
    # ============================================================
    print("\n=== JOIN comparison: pd.read_sql vs pd.merge (side-by-side) ===")

    # Read the two database tables into pandas
    books_df = pd.read_sql(
        "SELECT * FROM books",
        conn
    )

    categories_df = pd.read_sql(
        "SELECT * FROM categories",
        conn
    )

    # Reproduce JOIN using pandas only
    merged = pd.merge(
        books_df,
        categories_df,
        on="category_id",
        how="inner"
    )

    # Calculate ranking within each category
    merged["rn"] = (
        merged
        .sort_values(
            ["rating", "price_inr"],
            ascending=[False, False]
        )
        .groupby("category_name")
        .cumcount()
        + 1
    )

    # Keep top 3 per category
    merged_top3 = (
        merged[merged["rn"] <= 3]
        .sort_values(
            ["category_name", "rn"]
        )[
            [
                "category_name",
                "title",
                "rating",
                "price_inr"
            ]
        ]
        .reset_index(drop=True)
    )

    # Convert SQL JOIN result to DataFrame
    sql_join_df = pd.DataFrame(
        join_rows,
        columns=[
            "category_name",
            "title",
            "rating",
            "price_inr"
        ]
    ).reset_index(drop=True)

    # ============================================================
    # Side-by-side comparison
    # ============================================================
    side_by_side = pd.concat(
        [
            sql_join_df.add_prefix("sql_"),
            merged_top3.add_prefix("merge_")
        ],
        axis=1
    )

    # Compare the two results
    match = sql_join_df.equals(
        merged_top3.astype(
            sql_join_df.dtypes.to_dict()
        )
    )

    print(side_by_side.to_string(index=False))

    print(
        f"\nSQL JOIN result matches pd.merge result: {match}"
    )

    # ============================================================
    # Save JOIN comparison to output file
    # ============================================================
    with open(
        "query_outputs.txt",
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            "\n\n=== JOIN comparison: "
            "pd.read_sql vs pd.merge (side-by-side) ===\n"
        )

        f.write(
            side_by_side.to_string(index=False)
        )

        f.write(
            f"\n\nSQL JOIN result matches pd.merge result: {match}\n"
        )

    conn.close()


if __name__ == "__main__":
    main()