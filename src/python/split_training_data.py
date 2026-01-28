import pandas as pd
import os

"""
Splits raw data to: train.csv, val.scv, test.csv.
The split is based on release_date to simulate real-world forecasting:
  - Train: up to 2011 (3798 data points)
  - Validation: 2012–2013 (439 data points)
  - Test: 2014+ (557 data points)
Inputs:
  - data/tmdb/normalized_data.csv
Outputs:
  - data/Training/train.csv
  - data/Training/val.csv
  - data/Training/test.csv
"""

df = pd.read_csv("data/tmdb/normalized_data.csv")

df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
df = df.dropna(subset=['budget_log', 'release_date', 'revenue_log'])

train_end = pd.Timestamp('2011-12-31')
val_start, val_end = pd.Timestamp('2012-01-01'), pd.Timestamp('2013-12-31')
test_start = pd.Timestamp('2014-01-01')

train = df[df['release_date'] <= train_end]
val   = df[(df['release_date'] >= val_start) & (df['release_date'] <= val_end) ]
test  = df[(df['release_date'] >= test_start)]

print("Train size:", len(train))
print("Validation size:", len(val))
print("Test size:", len(test))

os.makedirs("data/Training", exist_ok=True)

train.to_csv("data/Training/train.csv", index=False)
val.to_csv("data/Training/val.csv", index=False)
test.to_csv("data/Training/test.csv", index=False)

print("Files saved: train.csv, val.csv, test.csv")
