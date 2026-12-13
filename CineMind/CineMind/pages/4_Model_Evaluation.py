"""Model Evaluation: every metric, both ranking protocols, tuning evidence."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import config
from src.app_ui import footer, load_service

st.set_page_config(page_title="CineMind - Model Evaluation", page_icon="📊", layout="wide")
service = load_service()
if service is None:
    st.stop()

st.title("📊 Model Evaluation")
st.caption("Held-out test block. Hyper-parameters were tuned on validation only; the test set was scored once.")

metrics = service.metrics
table = service.metrics_table()

st.subheader("Rating prediction and ranking quality")
display = table[
    ["model", "kind", "rmse", "mae", "sampled_precision@10", "sampled_recall@10",
     "sampled_ndcg@10", "sampled_hit_rate@10", "full_ndcg@10"]
].rename(
    columns={
        "model": "Model", "kind": "Type", "rmse": "RMSE", "mae": "MAE",
        "sampled_precision@10": "P@10", "sampled_recall@10": "R@10",
        "sampled_ndcg@10": "NDCG@10", "sampled_hit_rate@10": "HR@10",
        "full_ndcg@10": "NDCG@10 (full catalogue)",
    }
).round(4)
st.dataframe(display, hide_index=True, use_container_width=True)
st.caption(
    "P@10, R@10, NDCG@10 and HR@10 use the sampled protocol: one relevant film (test rating >= 4.0) "
    "against 99 unseen films, five draws per user. The last column ranks the whole unseen catalogue, "
    "which is why its values are an order of magnitude smaller."
)

st.divider()
c1, c2 = st.columns(2)
with c1:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    order = table.sort_values("rmse")
    ax.barh(order["model"], order["rmse"], color="#3b6ea5")
    ax.set_xlabel("RMSE (lower is better)")
    ax.set_title("Rating accuracy")
    ax.invert_yaxis()
    st.pyplot(fig)
with c2:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    order = table.sort_values("sampled_ndcg@10")
    ax.barh(order["model"], order["sampled_ndcg@10"], color="#3d7a4a")
    ax.set_xlabel("NDCG@10 (sampled, higher is better)")
    ax.set_title("Top-N ranking quality")
    ax.invert_yaxis()
    st.pyplot(fig)

st.divider()
st.subheader("Catalogue health")
health = table[
    ["model", "catalogue_coverage", "intra_list_diversity", "mean_popularity_percentile",
     "share_from_top_1pct", "novelty"]
].rename(
    columns={
        "model": "Model", "catalogue_coverage": "Coverage",
        "intra_list_diversity": "Diversity", "mean_popularity_percentile": "Popularity percentile",
        "share_from_top_1pct": "Share from top 1%", "novelty": "Novelty (bits)",
    }
).round(4)
st.dataframe(health, hide_index=True, use_container_width=True)
st.caption(
    "Coverage is the share of the catalogue appearing in at least one user's top 10. Diversity is "
    "1 minus the mean pairwise genre cosine inside a list. Popularity percentile runs from 0 (the "
    "most rated film) to 1 (the least). A model can score well on NDCG and still be a blockbuster "
    "conveyor belt; these columns are how you catch that."
)

st.divider()
st.subheader("Is the difference real? Paired t-tests on per-user RMSE")
sig = metrics.get("significance", {})
if sig:
    rows = []
    for name, payload in sig.items():
        rows.append(
            {
                "Comparison": name.replace("_vs_", " vs "),
                "Mean RMSE A": round(payload["mean_rmse_a"], 4),
                "Mean RMSE B": round(payload["mean_rmse_b"], 4),
                "t": round(payload["t_statistic"], 3),
                "p-value": f"{payload['p_value']:.2e}",
                "Significant at 0.05": "yes" if payload["significant_at_0.05"] else "no",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Paired by user across the 610 users, so a model that is better for most users shows up even when the gap is small.")

st.divider()
st.subheader("Tuning evidence (validation only)")
if config.TUNING_JSON.exists():
    with open(config.TUNING_JSON) as fh:
        tuning = json.load(fh)
    st.write("Chosen settings:", tuning["best"])
    grid = tuning["grid"]
    for name in ("user_cf", "item_cf_shrinkage", "item_cf", "content", "content_prior", "kmeans"):
        if name not in grid:
            continue
        frame = pd.DataFrame(grid[name]).round(4)
        st.markdown(f"**{name.replace('_', ' ').title()}**")
        st.dataframe(frame, hide_index=True, use_container_width=True)

st.divider()
st.subheader("Protocol notes for the viva")
st.markdown(
    "- **Split:** per-user chronological 70/15/15. Every user contributes to all three blocks, so no "
    "user is cold at evaluation time.\n"
    "- **No leakage:** user means, item statistics, the popularity prior, the genre profile and the "
    "TF-IDF vocabulary are all computed from the training block. Tags written after a user's last "
    "training rating are excluded from the item text.\n"
    "- **Tuning:** neighbourhood sizes, the item-CF shrinkage constant, the content alpha and the "
    "popularity weight, and the K-Means k were all selected on the validation block.\n"
    "- **Test:** scored once, after every choice was fixed. Nothing in the test block feeds back."
)
footer()
