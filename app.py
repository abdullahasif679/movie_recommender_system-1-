import os
import pickle
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


APP_DIR = Path(__file__).resolve().parent
MOVIES_FILE = APP_DIR / "movies_dict.pkl"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


def get_tmdb_api_key():
    """Read the TMDB key from Streamlit secrets or an environment variable."""
    try:
        key = st.secrets.get("TMDB_API_KEY", "")
    except Exception:
        key = ""
    return key or os.getenv("TMDB_API_KEY", "")


@st.cache_resource
def load_recommender():
    """Load the processed movie data and build a small sparse vector matrix."""
    if not MOVIES_FILE.exists():
        raise FileNotFoundError(
            f"Required file not found: {MOVIES_FILE.name}. "
            "Keep it in the same folder as app.py."
        )

    # This pickle is a project data file. Only load the trusted file supplied
    # with this application; never load pickle files from unknown sources.
    with MOVIES_FILE.open("rb") as file:
        movies_data = pickle.load(file)

    movies = pd.DataFrame(movies_data)

    required_columns = {"id", "title", "tags"}
    missing_columns = required_columns.difference(movies.columns)
    if missing_columns:
        raise ValueError(
            "movies_dict.pkl is missing these columns: "
            + ", ".join(sorted(missing_columns))
        )

    movies = movies.reset_index(drop=True)
    movies["title"] = movies["title"].fillna("").astype(str)
    movies["tags"] = movies["tags"].fillna("").astype(str)

    # These settings match the vectorization used to build the original
    # recommendation model. We calculate similarity for one selected movie
    # at a time instead of loading the 185 MB all-to-all matrix.
    vectorizer = CountVectorizer(max_features=5000, stop_words="english")
    vectors = vectorizer.fit_transform(movies["tags"])

    return movies, vectors


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def fetch_poster(movie_id, api_key):
    """Get a poster URL from TMDB. Return None if a poster cannot be fetched."""
    if not api_key:
        return None

    url = f"https://api.themoviedb.org/3/movie/{movie_id}"
    try:
        response = requests.get(
            url,
            params={"api_key": api_key, "language": "en-US"},
            timeout=10,
        )
        response.raise_for_status()
        poster_path = response.json().get("poster_path")
        if not poster_path:
            return None
        return f"{TMDB_IMAGE_BASE}{poster_path}"
    except (requests.RequestException, ValueError):
        return None


def recommend(movie_title, movies, vectors, number_of_recommendations=5):
    """Return the five most similar movies, excluding the selected movie."""
    matches = movies.index[movies["title"] == movie_title].tolist()
    if not matches:
        return []

    movie_index = matches[0]
    selected_vector = vectors[movie_index]
    scores = cosine_similarity(selected_vector, vectors).ravel()

    # Sorting is over only 4,806 scores and preserves the original row order
    # when scores are tied.
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )

    recommended_indices = [
        index for index in ranked_indices if index != movie_index
    ][:number_of_recommendations]

    return [movies.iloc[index] for index in recommended_indices]


def main():
    st.set_page_config(
        page_title="Movie Recommendation System",
        page_icon="🎬",
        layout="wide",
    )

    st.title("🎬 Movie Recommendation System")
    st.write(
        "Choose a movie you like and discover five movies with similar "
        "genres, story themes, cast, and director."
    )

    try:
        with st.spinner("Loading the movie recommender..."):
            movies, vectors = load_recommender()
    except Exception as error:
        st.error(f"The recommender could not be loaded: {error}")
        st.stop()

    api_key = get_tmdb_api_key()
    if not api_key:
        st.info(
            "Recommendations will still work, but posters will not appear "
            "until you add a TMDB API key to the app's secrets."
        )

    selected_movie = st.selectbox(
        "Select a movie",
        movies["title"].tolist(),
    )

    if st.button("Recommend", type="primary"):
        recommendations = recommend(selected_movie, movies, vectors)

        if not recommendations:
            st.warning("No recommendations were found for that movie.")
            return

        columns = st.columns(5)
        for column, movie in zip(columns, recommendations):
            with column:
                st.markdown(f"**{movie['title']}**")
                poster_url = fetch_poster(int(movie["id"]), api_key)
                if poster_url:
                    st.image(poster_url, width="stretch")
                else:
                    st.caption("Poster unavailable")

    st.caption("Movie metadata and poster images are provided by TMDB.")


if __name__ == "__main__":
    main()
