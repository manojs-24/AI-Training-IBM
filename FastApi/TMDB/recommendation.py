import pickle
import requests

# Load Data

movies = pickle.load(open("movies.pkl", "rb"))
similarity = pickle.load(open("similarity.pkl", "rb"))

# TMDB API Key

API_KEY = "d0ab57a91a6cf61b060ad9aa5be67970"

# Fetch Movie Poster

def fetch_poster(movie_id: int):

    url = (
        f"https://api.themoviedb.org/3/movie/"
        f"{movie_id}"
        f"?api_key={API_KEY}&language=en-US"
    )

    try:

        response = requests.get(url, timeout=10)

        response.raise_for_status()

        data = response.json()

        poster_path = data.get("poster_path")

        if poster_path:

            return (
                "https://image.tmdb.org/t/p/w500"
                + poster_path
            )

    except requests.exceptions.RequestException as e:

        print(f"Poster Error : {e}")

    return None


# Movie Recommendation

def recommend(movie_title: str):

    try:

        movie_index = movies[
            movies["title"] == movie_title
        ].index[0]

    except IndexError:

        return [], []

    distances = sorted(
        list(enumerate(similarity[movie_index])),
        reverse=True,
        key=lambda x: x[1]
    )

    recommended_movies = []

    recommended_posters = []

    for movie in distances[1:6]:

        movie_id = movies.iloc[movie[0]].movie_id

        recommended_movies.append(
            movies.iloc[movie[0]].title
        )

        poster = fetch_poster(movie_id)

        if poster:

            recommended_posters.append(poster)

        else:

            recommended_posters.append(
                "https://via.placeholder.com/500x750?text=No+Poster"
            )

    return recommended_movies, recommended_posters