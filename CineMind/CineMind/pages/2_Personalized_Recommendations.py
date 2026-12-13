"""Personalized Recommendations: existing user, or a brand-new visitor (cold start)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config
from src.app_ui import footer, load_service, recommendations_frame

st.set_page_config(page_title="CineMind - Recommendations", page_icon="🎯", layout="wide")
service = load_service()
if service is None:
    st.stop()

st.title("🎯 Personalized Recommendations")
st.caption("Every list on this page is produced by a fitted model. Nothing is hard-coded.")

tab_user, tab_new = st.tabs(["Existing user", "New visitor (cold start)"])

with tab_user:
    c1, c2, c3 = st.columns([1, 1.4, 1])
    user_id = c1.number_input(
        "User id", min_value=int(service.user_ids.min()), max_value=int(service.user_ids.max()),
        value=int(service.user_ids.min()), step=1,
    )
    algorithm = c2.selectbox(
        "Algorithm", list(service.ALGORITHMS.keys()),
        format_func=lambda k: service.ALGORITHMS[k], index=1,
    )
    k = c3.slider("How many films", 5, config.MAX_RECOMMENDATIONS, 10, step=5)

    if int(user_id) not in service.index.user_to_idx:
        st.error(f"User {user_id} is not in the dataset.")
        st.stop()

    cluster = service.user_cluster(int(user_id))
    history = service._train_frame().query("userId == @user_id")
    m1, m2, m3 = st.columns(3)
    m1.metric("Ratings in training", len(history))
    m2.metric("Their average rating", f"{history['rating'].mean():.2f}" if len(history) else "n/a")
    m3.metric("Audience segment", service.audience.label_for(cluster) if cluster is not None else "n/a")

    recs = service.recommend(int(user_id), algorithm, k)
    st.subheader(f"Top {len(recs)} for user {user_id} - {service.ALGORITHMS[algorithm]}")
    st.dataframe(recommendations_frame(recs), hide_index=True, use_container_width=True)
    st.caption(
        "Films the user already rated are excluded. 'Predicted stars' is the rating-prediction "
        "output; 'Rank score' is the ordering score the model actually sorts by."
    )

    with st.expander("Why these films? The user's nearest neighbours"):
        neighbours = service.neighbours(int(user_id), k=8)
        if neighbours:
            nb = pd.DataFrame(neighbours, columns=["Neighbour user", "Cosine similarity"])
            st.dataframe(nb, hide_index=True)
            st.caption(
                "User-based CF borrows the opinions of these users. Similarity is cosine on "
                "mean-centred ratings, so it measures agreement in direction, not in generosity."
            )
        else:
            st.info("This user has no positively correlated neighbours.")

    with st.expander("Compare all four algorithms side by side"):
        frames = []
        for key in service.ALGORITHMS:
            for rank, rec in enumerate(service.recommend(int(user_id), key, 5), start=1):
                frames.append(
                    {"Algorithm": service.ALGORITHMS[key], "Rank": rank, "Title": rec.title,
                     "Predicted stars": round(rec.predicted_rating, 2)}
                )
        pivot = pd.DataFrame(frames).pivot(index="Rank", columns="Algorithm", values="Title")
        st.dataframe(pivot, use_container_width=True)
        st.caption("Different algorithms surface different films. That disagreement is the point of comparing them.")

with tab_new:
    st.write(
        "A visitor with no history in the dataset. Rate at least "
        f"{config.MIN_RATINGS_FOR_PERSONALISATION} films and the content model builds a genre "
        "profile from those ratings using the same arithmetic as training."
    )
    search = st.text_input("Search films to rate", value="star wars", key="cold_search")
    candidates = service.search_movies(search, limit=25) if search.strip() else service.movies.head(0)

    if "cold_ratings" not in st.session_state:
        st.session_state.cold_ratings = {}

    if not candidates.empty:
        labels = {
            f"{r['title']} ({r['genres'].replace('|', ', ')})": int(r["movieId"])
            for _, r in candidates.iterrows()
        }
        pick = st.selectbox("Film", list(labels), key="cold_pick")
        value = st.slider("Your rating", 0.5, 5.0, 4.0, step=0.5, key="cold_value")
        if st.button("Add rating"):
            st.session_state.cold_ratings[labels[pick]] = float(value)
        if st.session_state.cold_ratings:
            st.write("Your ratings so far:")
            rated = service.movie_titles(list(st.session_state.cold_ratings.keys()))
            rated["Your rating"] = rated["movieId"].map(st.session_state.cold_ratings)
            st.dataframe(rated[["title", "genres", "Your rating"]].rename(columns={"title": "Title", "genres": "Genres"}),
                         hide_index=True)
            if st.button("Clear ratings"):
                st.session_state.cold_ratings = {}
                st.rerun()

    ratings = st.session_state.cold_ratings
    if len(ratings) < config.MIN_RATINGS_FOR_PERSONALISATION:
        st.info(
            f"Add {config.MIN_RATINGS_FOR_PERSONALISATION - len(ratings)} more rating(s) to get "
            "recommendations. With fewer, the profile has no signal and any list would be a guess."
        )
    else:
        try:
            recs = service.recommend_cold(ratings, k=10)
            st.subheader("Recommended for you")
            st.dataframe(recommendations_frame(recs), hide_index=True, use_container_width=True)
            profile = service.profile_from_ratings(ratings)
            genres = service.genres()
            top = sorted(zip(genres, profile), key=lambda p: -p[1])[:5]
            st.write("Your strongest genre affinities (mean-centred, in stars):")
            st.dataframe(
                pd.DataFrame(top, columns=["Genre", "Affinity"]).assign(
                    Affinity=lambda d: d["Affinity"].round(3)
                ),
                hide_index=True,
            )
            st.caption(
                "This is the content model: it compares your genre profile with each film's genre "
                "vector and adds a damped popularity prior to break ties."
            )
        except ValueError as exc:
            st.error(str(exc))
footer()
