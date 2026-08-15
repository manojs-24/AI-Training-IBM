import streamlit as st
import pickle
from recommendation import recommend

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

st.title("Movie Recommendation System")
st.write("Select a movie and get recommendations.")

# -----------------------------
# Load Data
# -----------------------------
movies = pickle.load(open("movies.pkl", "rb"))

movie_list = movies["title"].values

# -----------------------------
# Movie Selection
# -----------------------------
selected_movie = st.selectbox(
    "Choose a movie",
    movie_list
)

# -----------------------------
# Recommend Button
# -----------------------------
if st.button("Recommend Movies"):

    with st.spinner("Finding recommendations..."):

        names, posters = recommend(selected_movie)

    st.success("Recommendations Found!")

    cols = st.columns(5)

    for i in range(5):

        with cols[i]:

            if posters[i] != "No poster available":
                st.image(
                    posters[i],
                    use_container_width=True
                )

            st.markdown(
                f"**{names[i]}**"
            )