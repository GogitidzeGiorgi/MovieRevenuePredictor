import os
import kagglehub
import shutil

"""
    Downloads the TMDB movie metadata dataset from Kaggle
    and copies the CSV files to a local directory.
"""

print("Downloading TMDB dataset from Kaggle...")

path = kagglehub.dataset_download("tmdb/tmdb-movie-metadata")
print("Dataset downloaded to:", path)
print("Files in folder:", os.listdir(path))

os.makedirs("data/tmdb", exist_ok=True)
source_movies  = os.path.join(path, "tmdb_5000_movies.csv")
source_credits = os.path.join(path, "tmdb_5000_credits.csv")

destination_movies = os.path.join("data/tmdb", "movies.csv")
destination_credits = os.path.join("data/tmdb", "credits.csv")

shutil.copy(source_movies, destination_movies)    
shutil.copy(source_credits, destination_credits)

print("Files copied successfully:")
print("movies.csv :", os.path.abspath(destination_movies))
print("credits.csv :", os.path.abspath(destination_credits))
