import pandas as pd

"""
    Merges the Actor/Actress data into a single CSV.
Outputs:
  - data/Wikipedia/castConcat.csv
"""
target_df = pd.read_csv("data/Wikipedia/cast.csv")

target_male = target_df.drop(["Year", "Ref.", "Actress", "Earnings.1"], axis=1)
target_female = target_df.drop(["Year", "Ref.", "Actor", "Earnings"], axis=1)

target_male = target_male[target_male["Actor"]!="[data missing]"]
target_male["Earnings"] = target_male["Earnings"].apply(lambda x: int(float(x[1:4]) * 1_000_000))

target_female = target_female[target_female["Actress"]!="[data missing]"]
target_female = target_female[target_female["Actress"]!="—"]
target_female["Earnings.1"] = target_female["Earnings.1"].apply(lambda x: int(float(x[1:4]) * 1_000_000))

target_male.columns = ["Actor/Actress", "Earnings"]
target_female.columns = ["Actor/Actress", "Earnings"]

target_df = pd.concat([target_male, target_female])
target_df = target_df.sort_values("Earnings", ascending=False)
target_df = target_df.drop_duplicates("Actor/Actress")

target_df.to_csv("data/Wikipedia/castConcat.csv", index=False)