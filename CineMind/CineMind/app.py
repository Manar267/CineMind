"""CineMind - Home dashboard.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import config
from src.app_ui import eda_json, figure, footer, load_service, metrics_json
from src.assistant import assistant_mode

st.set_page_config(page_title="CineMind - Home", page_icon="🎬", layout="wide")

service = load_service()
st.title("🎬 CineMind")
st.subheader("Movie Recommendation & Audience Mining")
st.caption("AIE323 Data Mining - Project 5 - MovieLens ml-latest-small")

if service is None:
    st.stop()

facts = service.dataset_facts()
metrics = metrics_json()
test = metrics.get("models", {})
best_rmse = min(test.values(), key=lambda m: m["test"]["rmse"])["test"] if test else {}
best_ndcg_key = max(test, key=lambda k: test[k]["test"]["sampled_ndcg@10"]) if test else None
best_ndcg = test[best_ndcg_key]["test"] if best_ndcg_key else {}

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Ratings", f"{facts.get('n_ratings', 0):,}")
c2.metric("Users", f"{facts.get('n_users', 0):,}")
c3.metric("Films", f"{facts.get('n_movies', 0):,}")
c4.metric("Matrix sparsity", f"{facts.get('sparsity', 0) * 100:.2f}%")
c5.metric("Audience segments", service.audience.n_clusters)

st.divider()
left, right = st.columns([1.15, 1])

with left:
    st.markdown("### Headline results (held-out test block)")
    rows = []
    for key, payload in test.items():
        t = payload["test"]
        rows.append(
            {
                "Model": t["model"],
                "RMSE": round(t["rmse"], 4),
                "MAE": round(t["mae"], 4),
                "NDCG@10 (sampled)": round(t["sampled_ndcg@10"], 4),
                "Hit Rate@10 (sampled)": round(t["sampled_hit_rate@10"], 4),
                "Coverage": round(t["catalogue_coverage"], 4),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(
        "Sampled protocol: one relevant film against 99 unseen films. A random ranker scores "
        "0.10 on Hit Rate by construction, so that is the floor."
    )
    if best_rmse:
        st.success(
            f"Lowest RMSE: **{best_rmse['model']}** at {best_rmse['rmse']:.4f} "
            f"(global-mean baseline {test['baseline_mean']['test']['rmse']:.4f})."
        )
    if best_ndcg:
        st.info(
            f"Best Top-N ranking: **{best_ndcg['model']}** at NDCG@10 "
            f"{best_ndcg['sampled_ndcg@10']:.4f}."
        )

with right:
    st.markdown("### Dataset shape")
    eda = eda_json()
    st.write(
        f"The catalogue holds **{facts.get('n_ratings', 0):,} ratings** from "
        f"**{facts.get('n_users', 0):,} users** across **{facts.get('n_movies', 0):,} films**. "
        f"The training matrix is **{facts.get('sparsity', 0) * 100:.2f}% empty**, so almost every "
        "cell a recommender must score has never been observed."
    )
    st.write(
        f"Median activity is **{eda.get('median_ratings_per_user', 0):.0f} ratings per user** and "
        f"**{eda.get('median_ratings_per_movie', 0):.0f} ratings per film**; the 10% most rated films "
        f"absorb **{eda.get('top10_share_of_ratings', 0):.1f}%** of all ratings."
    )
    st.markdown("### What is running")
    st.write(
        f"- Smart Assistant mode: **{assistant_mode()}**\n"
        f"- Models: user-based CF, item-based CF, genre content filter, popularity and global-mean baselines, "
        f"K-Means with **{service.audience.n_clusters} segments**\n"
        f"- Tuned settings: user-CF neighbours **{service.best_params.get('user_cf_n_neighbours')}**, "
        f"item-CF neighbours **{service.best_params.get('item_cf_n_neighbours')}** with shrinkage "
        f"**{service.best_params.get('item_cf_shrinkage'):.0f}**, content alpha "
        f"**{service.best_params.get('content_alpha')}**"
    )

st.divider()
st.markdown("### The problem in one picture")
figure("03_ratings_per_movie.png", "Half of all rated films have a handful of ratings; a few have hundreds.")
st.caption(
    "Read this before trusting any single metric: the long tail is why item-based collaborative "
    "filtering needs significance weighting, and why a genre-only model cannot predict stars well."
)

st.divider()
st.markdown("### How to use this app")
st.write(
    "Use the pages in the sidebar. **Movie Explorer** looks up any film. "
    "**Personalized Recommendations** runs the models for a user or for a new visitor. "
    "**Audience Mining** shows the K-Means segments. **Model Evaluation** holds every metric. "
    "**Smart Assistant** answers questions from the project's own numbers. "
    "**What-If Analysis** changes an input and re-runs the model."
)
footer()
