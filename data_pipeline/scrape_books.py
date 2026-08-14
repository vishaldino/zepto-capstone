"""
scrape_books.py
----------------
Scrapes books.toscrape.com (a public scraping-practice site, no login/API key
needed) across at least 3 categories and writes the raw rows to
raw_books.csv. This raw CSV is exactly what clean_load.py expects as input.

Run:
    python scrape_books.py

Requires internet access (this sandbox does not have it — see README).
"""
import time
import csv
import requests
from bs4 import BeautifulSoup

BASE = "https://books.toscrape.com/"
CATALOGUE = BASE + "catalogue/"

# Pick 3+ categories (you can add more / change these — any >=3 works)
CATEGORIES = [
    "travel_2",
    "mystery_3",
    "historical-fiction_4",
    "classics_6",
    "poetry_23",
]

HEADERS = {"User-Agent": "Mozilla/5.0 (capstone-scraper educational use)"}


def parse_rating(tag_classes):
    words = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}
    for cls in tag_classes:
        if cls in words:
            return cls  # keep as text here; numeric conversion happens in cleaning
    return None


def scrape_category(slug, rows):
    url = f"{BASE}catalogue/category/books/{slug}/index.html"
    page = 1
    while url:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            break
        soup = BeautifulSoup(resp.text, "html.parser")
        books = soup.select("article.product_pod")
        for b in books:
            title = b.h3.a["title"]
            price_text = b.select_one("p.price_color").get_text(strip=True)
            rating_classes = b.select_one("p.star-rating")["class"]
            rating_word = parse_rating(rating_classes)
            availability = b.select_one("p.instock.availability").get_text(strip=True)
            category_name = slug.rsplit("_", 1)[0].replace("-", " ").title()
            rows.append(
                {
                    "title": title,
                    "price": price_text,
                    "star_rating": rating_word,
                    "availability": availability,
                    "category": category_name,
                }
            )
        next_link = soup.select_one("li.next a")
        if next_link:
            url = url.rsplit("/", 1)[0] + "/" + next_link["href"]
            page += 1
            time.sleep(0.3)  # be polite
        else:
            url = None


def main():
    rows = []
    for slug in CATEGORIES:
        scrape_category(slug, rows)
        print(f"scraped category '{slug}', running total rows: {len(rows)}")

    with open("raw_books.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["title", "price", "star_rating", "availability", "category"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done. Wrote {len(rows)} rows to raw_books.csv across {len(CATEGORIES)} categories.")


if __name__ == "__main__":
    main()
