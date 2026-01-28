import requests
from bs4 import BeautifulSoup
import pandas as pd
from io import StringIO
import sys

"""
    Extracts the highest-paid Actor/Actress data from Wikipedia and saves it as CSV.
Outputs:
  - data/Wikipedia/cast.csv
"""

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/115.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

HTML = requests.get("https://en.wikipedia.org/wiki/List_of_highest-paid_film_actors",
                    headers=HEADERS).text

SOUP = BeautifulSoup(HTML, "html.parser")

TABLES = SOUP.find_all("table", class_="wikitable")

target_df = None

for t in TABLES:
    try:
        df = pd.read_html(StringIO(str(t)))[0]
        cols = [str(c).lower() for c in df.columns]
        if any("earning" in c for c in cols):
            target_df = df
            break
    except:
        pass

if target_df is None:
    sys.exit("NO TABLE FOUND")

print(target_df)
target_df.to_csv("data/Wikipedia/cast.csv", index=False)
