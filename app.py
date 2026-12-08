"""
Movie Recommendation System
===========================

A beginner-friendly content-based movie recommender.

How it works:
    1. Load the movie dataset (movies.csv).
    2. Merge the text features (genres, keywords, tagline, cast, director).
    3. Turn that text into a bag-of-words matrix with CountVectorizer.
    4. Compute cosine similarity between every pair of movies.
    5. Ask the user for a movie title and print the closest matches.

Usage:
    python app.py
    python app.py "The Dark Knight"
    python app.py "avatar" --top 10
"""

import argparse
import difflib
import re
import sys

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATASET_PATH = "movies.csv"

# Columns that describe a movie's content. They are joined into one text blob.
TEXT_FEATURES = ["genres", "keywords", "tagline", "cast", "director"]

# How many titles to show by default.
DEFAULT_RECOMMENDATIONS = 30

# Words are reduced to their root form so that "spaceship" and "spaceships"
# (or "director" and "directors") are treated as the same feature.
stemmer = PorterStemmer()


def load_movies(path=DATASET_PATH):
    """Load the dataset and replace missing text values with empty strings."""
    movies = pd.read_csv(path)

    missing_columns = [column for column in TEXT_FEATURES if column not in movies.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    for column in TEXT_FEATURES:
        movies[column] = movies[column].fillna("")

    return movies


def stem_text(text):
    """Lowercase a piece of text and reduce each word to its stem."""
    words = re.findall(r"[a-z]+", text.lower())
    return " ".join(stemmer.stem(word) for word in words)


def build_feature_text(movies):
    """Combine the selected columns into a single searchable text per movie."""
    combined = (
        movies["genres"]
        + " "
        + movies["keywords"]
        + " "
        + movies["tagline"]
        + " "
        + movies["cast"]
        + " "
        + movies["director"]
    )
    return combined.apply(stem_text)


def build_similarity_matrix(movies):
    """Convert the combined text into vectors and score movie-to-movie similarity."""
    feature_text = build_feature_text(movies)

    vectorizer = CountVectorizer(stop_words="english")
    feature_vectors = vectorizer.fit_transform(feature_text)

    return cosine_similarity(feature_vectors)


def find_movie_position(movies, movie_name):
    """Find the dataset row that best matches what the user typed.

    The search tries a few simple steps, from the strictest to the loosest:
    an exact title match, then titles that contain the typed text, and
    finally a fuzzy match for small spelling mistakes.
    """
    query = movie_name.strip().lower()
    if not query:
        return None, None

    titles = movies["title"].tolist()
    titles_by_lowercase = {title.lower(): position for position, title in zip(movies.index, titles)}

    if query in titles_by_lowercase:
        position = titles_by_lowercase[query]
        return position, movies.loc[position, "title"]

    # "dark knight" should find "The Dark Knight" before "The Dark Knight Rises".
    partial_matches = [title for title in titles if query in title.lower()]
    if partial_matches:
        matched_title = min(partial_matches, key=len)
        return movies.index[movies["title"] == matched_title][0], matched_title

    close_matches = difflib.get_close_matches(query, titles, n=1, cutoff=0.6)
    if not close_matches:
        return None, None

    matched_title = close_matches[0]
    return movies.index[movies["title"] == matched_title][0], matched_title


def recommend_movies(movies, similarity, movie_position, top_n=DEFAULT_RECOMMENDATIONS):
    """Return the titles with the highest cosine similarity to the given movie."""
    scores = similarity[movie_position]

    # np.argsort sorts ascending, so reverse it to get the best matches first.
    ranked_positions = np.argsort(scores)[::-1]

    recommendations = []
    for position in ranked_positions:
        if position == movie_position:
            continue  # do not recommend the movie the user already picked

        recommendations.append(movies.iloc[position]["title"])
        if len(recommendations) == top_n:
            break

    return recommendations


def show_recommendations(movies, similarity, movie_name, top_n=DEFAULT_RECOMMENDATIONS):
    """Look up a movie and print its recommendations. Returns True on success."""
    position, matched_title = find_movie_position(movies, movie_name)

    if position is None:
        print(f'\nSorry, no movie close to "{movie_name}" was found in the dataset.')
        print("Try a shorter or differently spelled title.")
        return False

    print(f"\nClosest match in the dataset: {matched_title}")
    print("\nMovies suggested for you:\n")

    titles = recommend_movies(movies, similarity, position, top_n=top_n)
    for rank, title in enumerate(titles, start=1):
        print(f"{rank}. {title}")

    print()
    return True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Recommend movies similar to one you like.")
    parser.add_argument(
        "movie",
        nargs="?",
        help="movie title to base the recommendations on (prompted if omitted)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=DEFAULT_RECOMMENDATIONS,
        help=f"number of recommendations to show (default: {DEFAULT_RECOMMENDATIONS})",
    )
    parser.add_argument(
        "--dataset",
        default=DATASET_PATH,
        help=f"path to the movie CSV file (default: {DATASET_PATH})",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    try:
        movies = load_movies(args.dataset)
    except FileNotFoundError:
        print(f'Dataset not found: "{args.dataset}"')
        print("Run this script from the project folder so movies.csv can be found.")
        return 1

    print(f"Loaded {len(movies)} movies. Building the similarity matrix...")
    similarity = build_similarity_matrix(movies)
    print("Ready.")

    movie_name = args.movie
    if not movie_name:
        try:
            movie_name = input("Enter your favourite movie name: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 1

    if not show_recommendations(movies, similarity, movie_name, top_n=args.top):
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
