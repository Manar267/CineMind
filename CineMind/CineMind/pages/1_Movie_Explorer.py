"""Movie Explorer: look up a film, see its data and its model neighbours."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app_ui import footer, load_service

st.set_page_config(page_title="CineMind - Movie Explorer", page_icon="🔍", layout="wide")
service = load_service()
if service is None:
    st.stop()

st.title("🔍 Movie Explorer")
st.caption("Search the catalogue, inspect a film's statistics, and see what the item-item model thinks is similar.")

query = st.text_input("Search by title", value="Toy Story", help="Partial titles work. Case does not matter.")
matches = service.search_movies(query, limit=40) if query.strip() else service.movies.head(0)

if matches.empty:
    st.warning("No film matches that search. Try a shorter fragment, for example 'star' or 'godfather'.")
    st.stop()

options = {f"{row['title']}  ({row['genres'].replace('|', ', ')})": int(row["movieId"]) for _, row in matches.iterrows()}
choice = st.selectbox("Matching films", list(options))
movie_id = options[choice]
row = service.movie_row(movie_id)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Release year", int(row["release_year"]) if row["release_year"] else "unknown")
c2.metric("Ratings (training)", f"{int(row['item_rating_count']):,}")
c3.metric("Mean rating", f"{float(row['item_rating_mean'] if 'item_rating_mean' in row else row['item_mean_rating']):.3f}")
c4.metric("Popularity score", f"{float(row['bayesian_score']):.3f}")

st.write(f"**Genres:** {row['genres'].replace('|', ', ')}")
st.caption(
    "The popularity score is the damped (Bayesian) average used everywhere in this project: "
    "it pulls films with very few ratings back toward the catalogue mean."
)

st.divider()
st.subheader("Similar films (item-item collaborative filtering)")
pairs = service.similar_movies(movie_id, k=10)
if not pairs:
    st.info(
        "This film has too few co-ratings for the item-item model to place it in a neighbourhood. "
        "That is a real limitation of the data, not a bug: with about seven ratings per film most "
        "item pairs never share a rater."
    )
else:
    table = service.movie_titles([m for m, _ in pairs])
    table["Similarity"] = [round(s, 4) for _, s in pairs]
    st.dataframe(
        table.rename(
            columns={
                "title": "Title",
                "genres": "Genres",
                "release_year": "Year",
                "item_rating_count": "Ratings",
                "bayesian_score": "Popularity",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "Similarity is the adjusted cosine with significance weighting (n/(n+lambda)), so two films "
        "that share a single rater do not count as identical."
    )

st.divider()
st.subheader("How this film is rated across the audience")
train = service._train_frame()
history = train[train["movieId"] == movie_id]
if history.empty:
    st.info("This film has no ratings in the training block.")
else:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    counts = history["rating"].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#3b6ea5")
    ax.set_xlabel("Stars")
    ax.set_ylabel("Ratings")
    ax.set_title(f"Training rating distribution ({len(history)} ratings)")
    st.pyplot(fig)
    clusters = service.cluster_labels.reindex(history["userId"]).dropna()
    if len(clusters):
        shares = clusters.value_counts().rename("ratings").to_frame()
        shares["segment"] = [service.audience.label_for(int(c)) for c in shares.index]
        st.write("Which audience segments rated it:")
        st.dataframe(shares.reset_index(drop=True)[["segment", "ratings"]], hide_index=True)
footer()
