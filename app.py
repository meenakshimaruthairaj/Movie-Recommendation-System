import pandas as pd
import ast
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 1. Page settings

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)


# 2. Load datasets

@st.cache_data
def load_data():

    movies = pd.read_csv("tmdb_5000_movies.csv")
    credits = pd.read_csv("tmdb_5000_credits.csv")

    credits = credits.rename(columns={"movie_id": "id"})

    movies = movies.merge(
        credits,
        on="id",
        suffixes=("_movie", "_credits")
    )

    return movies


# 3. Convert movie details

def convert(text):

    try:
        data = ast.literal_eval(text)
        return [item["name"] for item in data]
    except:
        return []


# 4. Get director

def get_director(text):

    try:
        data = ast.literal_eval(text)

        for item in data:
            if item["job"] == "Director":
                return item["name"]

        return ""

    except:
        return ""


# 5. Prepare movie data

@st.cache_data
def prepare_data():

    movies = load_data()

    title_column = (
        "title_movie"
        if "title_movie" in movies.columns
        else "title_x"
    )

    if title_column not in movies.columns:
        title_column = "title"

    movies["genres_list"] = movies["genres"].apply(convert)
    movies["keywords_list"] = movies["keywords"].apply(convert)

    movies["cast_list"] = movies["cast"].apply(
        lambda x: convert(x)[:3]
    )

    movies["director"] = movies["crew"].apply(get_director)

    if "overview" not in movies.columns:
        movies["overview"] = ""

    movies["overview"] = movies["overview"].fillna("")

    movies["tags"] = (
        movies["overview"] + " " +
        movies["genres_list"].apply(lambda x: " ".join(x)) + " " +
        movies["keywords_list"].apply(lambda x: " ".join(x)) + " " +
        movies["cast_list"].apply(lambda x: " ".join(x)) + " " +
        movies["director"]
    )

    columns = [
        "id",
        title_column,
        "tags",
        "genres_list",
        "vote_average"
    ]

    if "poster_path" in movies.columns:
        columns.append("poster_path")

    if "original_language" in movies.columns:
        columns.append("original_language")

    new_df = movies[columns].copy()

    new_df = new_df.rename(
        columns={title_column: "title"}
    )

    new_df = new_df.dropna(subset=["title"])
    new_df = new_df.drop_duplicates(subset=["title"])

    new_df["tags"] = new_df["tags"].fillna("")

    return new_df.reset_index(drop=True)


# 6. Machine learning model

@st.cache_resource
def create_model(tags):

    tfidf = TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )

    vectors = tfidf.fit_transform(tags)

    return vectors


# 7. Recommendation function

def recommend(movie_name, new_df, vectors, genre_filter):

    movie_index = new_df[
        new_df["title"].str.lower() == movie_name.lower()
    ].index

    if len(movie_index) == 0:
        return []

    index = movie_index[0]

    scores = cosine_similarity(
        vectors[index],
        vectors
    ).flatten()

    movie_indices = scores.argsort()[::-1]

    recommendations = []

    for i in movie_indices:

        if i == index:
            continue

        movie = new_df.iloc[i]

        if genre_filter != "All Genres":
            if genre_filter not in movie["genres_list"]:
                continue

        recommendations.append((movie, scores[i]))

        if len(recommendations) == 5:
            break

    return recommendations


# 8. Load prepared data

try:
    new_df = prepare_data()
    vectors = create_model(tuple(new_df["tags"]))

except Exception as error:
    st.error("Unable to load movie dataset.")
    st.write(error)
    st.stop()


# 9. Application design

st.title("🎬 Movie Recommendation System")

st.write(
    "Discover movies based on your favourite movies!"
)

st.divider()

st.subheader("Find Your Next Favourite Movie")

col1, col2 = st.columns(2)

with col1:

    genres = ["All Genres"]

    for movie_genres in new_df["genres_list"]:
        for genre in movie_genres:
            if genre not in genres:
                genres.append(genre)

    selected_genre = st.selectbox(
        "Choose Genre",
        genres
    )

with col2:

    language_names = {
        "ta": "Tamil",
        "hi": "Hindi",
        "te": "Telugu",
        "ml": "Malayalam",
        "kn": "Kannada",
        "en": "English"
    }

    if "original_language" in new_df.columns:

        available_languages = sorted(
            new_df["original_language"].dropna().unique()
        )

        language_options = ["All Languages"]

        for code in available_languages:
            language_options.append(
                language_names.get(code, code.upper())
            )

        selected_language = st.selectbox(
            "Choose Language",
            language_options
        )

    else:
        selected_language = "All Languages"
        st.info("Language information is unavailable in this dataset.")


# 10. Filter movies

filtered_movies = new_df.copy()

if selected_genre != "All Genres":

    filtered_movies = filtered_movies[
        filtered_movies["genres_list"].apply(
            lambda x: selected_genre in x
        )
    ]

if (
    selected_language != "All Languages"
    and "original_language" in filtered_movies.columns
):

    selected_code = next(
        (
            code for code, name in language_names.items()
            if name == selected_language
        ),
        selected_language.lower()
    )

    filtered_movies = filtered_movies[
        filtered_movies["original_language"] == selected_code
    ]


# 11. Movie selection

if filtered_movies.empty:

    st.warning("No movies found for this selection.")

else:

    movie_names = sorted(filtered_movies["title"].tolist())

    selected_movie = st.selectbox(
        "Select Your Favourite Movie",
        movie_names
    )

    if st.button("✨ Recommend Movies", use_container_width=True):

        results = recommend(
            selected_movie,
            new_df,
            vectors,
            selected_genre
        )

        if results:

            st.divider()
            st.subheader("🍿 Recommended Movies")

            columns = st.columns(5)

            for i, result in enumerate(results):

                movie, score = result

                with columns[i]:

                    if (
                        "poster_path" in movie.index
                        and pd.notna(movie["poster_path"])
                        and str(movie["poster_path"]).strip()
                    ):

                        poster_url = (
                            "https://image.tmdb.org/t/p/w500/"
                            + str(movie["poster_path"])
                        )

                        st.image(poster_url, use_container_width=True)

                    st.markdown(f"**{movie['title']}**")

                    st.write(
                        "⭐ Rating:",
                        round(float(movie["vote_average"]), 1)
                    )

                    st.caption(
                        "Similarity: " + str(round(float(score) * 100, 1)) + "%"
                    )

        else:

            st.warning("No similar movies found.")
            indian_movies=pd.read_csv("movies_metadata.csv")
            print(indian_movies[["title","original_language"]].head())