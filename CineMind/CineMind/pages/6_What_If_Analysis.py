"""What-If Analysis: change an input, re-run the real model, compare."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import config
from src.app_ui import footer, load_service
from src.whatif import WhatIfEngine

st.set_page_config(page_title="CineMind - What-If", page_icon="🧪", layout="wide")
service = load_service()
if service is None:
    st.stop()

engine = WhatIfEngine(service)
st.title("🧪 What-If Analysis")
st.caption("Change a genre, a history, a rating or a model setting and re-run the real inference.")

st.warning(config.CAUSATION_DISCLAIMER)

user_id = st.number_input(
    "User id", min_value=int(service.user_ids.min()), max_value=int(service.user_ids.max()),
    value=int(service.user_ids.min()), step=1,
)
k = st.slider("List length", 5, 20, 10, step=5)

scenario = st.radio(
    "Scenario",
    [
        "1. Genre emphasis",
        "2. Add or remove watched films",
        "3. Change the algorithm",
        "4. Change the rating of a genre",
    ],
    horizontal=False,
)

result = None
try:
    if scenario.startswith("1"):
        genres = service.genres()
        default_genre = ["comedy"] if "comedy" in genres else genres[:1]
        boost = st.multiselect(
            "Genres to push", genres, default=default_genre,
            format_func=lambda g: g.replace("-", " ").title(),
        )
        strength = st.slider("Affinity shift (stars)", -2.0, 2.0, 1.0, step=0.25)
        if st.button("Run scenario", type="primary"):
            result = engine.genre_emphasis(int(user_id), boost, strength, k)

    elif scenario.startswith("2"):
        search = st.text_input("Search films to add", value="godfather")
        candidates = service.search_movies(search, limit=20) if search.strip() else service.movies.head(0)
        add: dict[int, float] = {}
        if not candidates.empty:
            labels = {
                f"{r['title']} ({r['genres'].replace('|', ', ')})": int(r["movieId"])
                for _, r in candidates.iterrows()
            }
            pick = st.selectbox("Film to add", list(labels))
            value = st.slider("Rating you would give it", 0.5, 5.0, 5.0, step=0.5)
            add = {labels[pick]: float(value)}
        history = service._train_frame().query("userId == @user_id")
        remove_labels = {
            f"{r['title']}": int(r["movieId"])
            for _, r in service.movie_titles(history["movieId"].tolist()).head(30).iterrows()
        }
        remove = st.multiselect("Films to remove from the history", list(remove_labels))
        if st.button("Run scenario", type="primary"):
            result = engine.watched_films(
                int(user_id), add, [remove_labels[x] for x in remove], k
            )

    elif scenario.startswith("3"):
        algorithm = st.selectbox(
            "Replace item-based CF with",
            [k2 for k2 in service.ALGORITHMS if k2 != "item_cf"],
            format_func=lambda x: service.ALGORITHMS[x],
        )
        if st.button("Run scenario", type="primary"):
            result = engine.algorithm_settings(int(user_id), algorithm, k)

    else:
        genre_options = service.genres()
        genre = st.selectbox(
            "Genre", genre_options,
            index=genre_options.index("drama") if "drama" in genre_options else 0,
            format_func=lambda g: g.replace("-", " ").title(),
        )
        shift = st.slider("Treat every film in this genre as if rated this much differently", -2.0, 2.0, -1.0, step=0.25)
        if st.button("Run scenario", type="primary"):
            result = engine.rating_shift(int(user_id), genre, shift, k)
except ValueError as exc:
    st.error(str(exc))

if result is not None:
    st.divider()
    st.subheader(result.name)
    st.write(result.description)

    c1, c2, c3 = st.columns(3)
    c1.metric("Films that appeared", len(result.appeared))
    c2.metric("Films that dropped out", len(result.removed))
    kept = result.table[result.table["status"] == "kept"]
    c3.metric("Films kept", len(kept))

    left, right = st.columns(2)
    with left:
        st.markdown("**Original top list**")
        st.dataframe(
            pd.DataFrame(
                [{"Rank": i + 1, "Title": r.title, "Score": round(r.rank_score, 4)}
                 for i, r in enumerate(result.original)]
            ),
            hide_index=True, use_container_width=True,
        )
    with right:
        st.markdown("**Modified top list**")
        st.dataframe(
            pd.DataFrame(
                [{"Rank": i + 1, "Title": r.title, "Score": round(r.rank_score, 4)}
                 for i, r in enumerate(result.modified)]
            ),
            hide_index=True, use_container_width=True,
        )

    st.markdown("**Rank changes**")
    st.dataframe(
        result.table.rename(
            columns={
                "title": "Title", "rank_original": "Original rank",
                "rank_modified": "Modified rank", "rank_change": "Rank change",
                "status": "Status", "score_modified": "Modified score",
            }
        )[["Title", "Status", "Original rank", "Modified rank", "Rank change", "Modified score"]],
        hide_index=True, use_container_width=True,
    )
    st.caption("A positive rank change means the film moved up. Blank ranks mean it was absent from that list.")

    if result.appeared or result.removed:
        fig, ax = plt.subplots(figsize=(7.6, 3.0))
        labels, values, colors = [], [], []
        for title in result.appeared[:6]:
            labels.append(title[:38]); values.append(1); colors.append("#3d7a4a")
        for title in result.removed[:6]:
            labels.append(title[:38]); values.append(-1); colors.append("#a5533b")
        ax.barh(range(len(labels)), values, color=colors)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xticks([])
        ax.set_title("Appeared (green) and dropped out (red)")
        ax.invert_yaxis()
        st.pyplot(fig)

    for note in result.notes:
        st.info(note)
    st.error(config.CAUSATION_DISCLAIMER)
footer()
