import pandas as pd
import numpy as np
import ast

"""
    Prepares Data for training.
    Standardizes strings to numbers, and scales budget, revenue, popularity and vote count to logarithmic scale.
Inputs:
  - data/tmdb/movies.csv
  - data/tmdb/credits.csv
Outputs:
  - data/tmdb/final.csv
  - data/tmdb/normalized_data.csv
"""

def json_to_py_obj(s):
    try:
        return ast.literal_eval(s) if isinstance(s, str) else s
    except (ValueError, SyntaxError):
        return None
    
def standardize_string(DF, SOURCE_COLUMN_NAME, LIST, COLUMN_PREFIX):
    temp_df = DF.copy()

    for STRING in LIST:
        temp_df[COLUMN_PREFIX + STRING] = 0
        for i, ROW in temp_df.iterrows():
            if STRING.lower() in  str(temp_df.loc[i, SOURCE_COLUMN_NAME]).lower():
                temp_df.loc[i, COLUMN_PREFIX + STRING] = 1
    return temp_df

def standardize_number(df, COLUMN_NAME, FORMAT):
    POSITIVE_VALUES = df.loc[df[COLUMN_NAME] > 0, COLUMN_NAME]
    if FORMAT == 'log':
        MEAN_VALUE = np.exp(np.mean(np.log(POSITIVE_VALUES))) #Geometric Mean
    elif FORMAT == 'linear':
        MEAN_VALUE = np.mean(POSITIVE_VALUES) #Mean
    else:
        raise ValueError("Wrong format " + str(FORMAT) + " Must be 'log' or 'linear'.")

    df[COLUMN_NAME] = df[COLUMN_NAME].fillna(MEAN_VALUE)    #Replace Null with (Geometric) Mean
    df.loc[df[COLUMN_NAME] <= 0, COLUMN_NAME] = MEAN_VALUE  #Replace Non-positive with (Geometric) Mean
    df[COLUMN_NAME + '_' + FORMAT] = np.log1p(df[COLUMN_NAME])

    return df

def preprocess_data(df):
    for col in ['genres', 'cast', 'crew']:
        df[col] = df[col].apply(json_to_py_obj)

    df = df[df["status"] == "Released"] # Keep only Released movies in DataFrame

    df = df.drop(columns=["id", "movie_id", "homepage", "original_title", "keywords", "overview", "status", "tagline", "title", "runtime"]).copy()

    
    #Standardize Language
    df["original_language_st"] = np.where(df["original_language"] == "en", 1, 0)

    #Standardize Spoken Languages
    df["spoken_languages_st"] = df["spoken_languages"].str.contains("English", case=False, na=False).astype(int)

    #Standardize Country
    df["production_countries_st"] = df["production_countries"].str.contains("United States of America", case=False, na=False).astype(int)

    #Standardize Studios
    STUDIO_LIST = ["Universal", "Warner Bro", "Paramount", "Sony", "Walt Disney", "Lionsgate"]
    df = standardize_string(df, "production_companies", STUDIO_LIST, "studio:")
    
    #Standardize Genres
    GENRE_LIST = ["drama", "comedy", "thriller", "action", "romance", "adventure",
                  "crime", "horror","science fiction", "family", "fantasy",
                  "mystery","history", "music", "war", "documentary", "western"]
    df = standardize_string(df, "genres", GENRE_LIST, "genre:")

    #Standardize Cast 

    cast_list = []

    # Count actor frequency
    actor_counts = {}

    for casting in df["cast"]:
        for actor in casting:
            name = actor["name"]
            actor_counts[name] = actor_counts.get(name, 0) + 1

    cast_temp_dictionary = {
        name: count
        for name, count in actor_counts.items()
        if count > 21
    }

    SORTED_CAST = sorted(cast_temp_dictionary.items(), key=lambda item: (item[1], item[0]), reverse=True)
    for x in SORTED_CAST:
        cast_list.append(x[0])

    df = standardize_string(df, "cast", cast_list, "cast:")

    #Standardize Directors
    DIRECTOR_LIST = ['James Gunn', 'Clint Eastwood', 'Todd Phillips', 'Brad Bird', 'George Lucas',
                  'Gore Verbinski','Francis Lawrence', 'Bryan Singer', 'Pierre Coffin', 'Roland Emmerich',
                  'Shawn Levy', 'Chris Columbus', 'James Wan', 'Chris Renaud', 'Sam Raimi', 'Ron Howard',
                  'Jon Favreau','Robert Zemeckis', 'J.J. Abrams', 'Tim Burton', 'Ridley Scott', 'Christopher Nolan',
                  'David Yates', 'Michael Bay', 'Peter Jackson', 'Joe Russo', 'Anthony Russo', 'James Cameron', 'Steven Spielberg']
    
    df = standardize_string(df, "crew", DIRECTOR_LIST, "director:")

    #Standardize Budget
    df = standardize_number(df, 'budget', 'log')

    #Standardize Revenue
    df = standardize_number(df, 'revenue', 'log')

    #Standardize Popularity
    df = standardize_number(df, 'popularity', 'log')

    #Standardize Vote Count
    df = standardize_number(df, 'vote_count', 'log')

    #Standardize Vote Average
    df = standardize_number(df, 'vote_average', 'linear')
    
    final_df = df.drop(columns=["budget", "popularity", "revenue", "vote_average", "vote_count", "crew", "cast", "genres", "production_companies", "production_countries", "original_language", "spoken_languages"]).copy()

    return final_df

movies  = pd.read_csv("data/tmdb/movies.csv")
credits = pd.read_csv("data/tmdb/credits.csv")
movies['id']  = movies['id'].astype('int64')
credits['id'] = credits['movie_id'].astype('int64')
df = movies.merge(
    credits,
    left_on='id',
    right_on='movie_id',
    how='inner',
    suffixes=('', '_cred')
)

final_df = preprocess_data(df)
print(final_df)

final_df.to_csv("data/tmdb/final.csv", index = False)

normalized_data = final_df.drop(columns = ["title_cred", "id_cred"]).copy()
normalized_data.to_csv("data/tmdb/normalized_data.csv", index = False)
