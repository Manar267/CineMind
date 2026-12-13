"""Audience Mining: K-Means segments with the elbow and silhouette evidence."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.app_ui import footer, load_service

st.set_page_config(page_title="CineMind - Audience Mining", page_icon="👥", layout="wide")
service = load_service()
if service is None:
    st.stop()

st.title("👥 Audience Mining")
st.caption("K-Means on each user's genre watch-mix profile, with the diagnostics used to choose k.")

diagnostics = service.metrics.get("clustering", {}).get("diagnostics", {})
summary = service.cluster_summary()

c1, c2, c3 = st.columns(3)
c1.metric("Segments (k)", service.audience.n_clusters)
c2.metric("Users segmented", int(len(service.cluster_labels)))
best_sil = max(diagnostics.get("silhouette", [0])) if diagnostics else 0.0
c3.metric("Best silhouette", f"{best_sil:.3f}")

st.divider()
st.subheader("Why this k")
left, right = st.columns(2)
with left:
    if diagnostics:
        fig, ax = plt.subplots(figsize=(5.4, 3.2))
        ax.plot(diagnostics["k"], diagnostics["inertia"], marker="o", color="#3b6ea5")
        ax.axvline(service.audience.n_clusters, linestyle="--", color="#a5533b", label="chosen k")
        ax.set_xlabel("k")
        ax.set_ylabel("Inertia")
        ax.set_title("Elbow: within-cluster sum of squares")
        ax.legend()
        st.pyplot(fig)
        st.caption(
            "Inertia falls monotonically with k, so the elbow alone is ambiguous. It is reported "
            "because the brief asks for it, not because it decides."
        )
with right:
    if diagnostics:
        fig, ax = plt.subplots(figsize=(5.4, 3.2))
        ax.plot(diagnostics["k"], diagnostics["silhouette"], marker="o", color="#3d7a4a")
        ax.axvline(service.audience.n_clusters, linestyle="--", color="#a5533b", label="chosen k")
        ax.set_xlabel("k")
        ax.set_ylabel("Silhouette")
        ax.set_title("Silhouette score")
        ax.legend()
        st.pyplot(fig)
        st.caption(
            "k is chosen by the silhouette peak, with a floor of three segments so the result is "
            "usable as a segmentation. Silhouette values near 0.1 mean the clusters are real but "
            "soft: taste is a continuum, and this is not a set of well-separated tribes."
        )

st.divider()
st.subheader("The segments")
st.dataframe(
    summary.rename(
        columns={
            "cluster": "Cluster",
            "label": "Segment",
            "size": "Users",
            "top_genres": "Strongest genres",
            "top_genre_affinity": "Top affinity",
            "mean_rating": "Mean rating",
            "mean_activity": "Mean ratings",
            "mean_entropy": "Genre entropy",
        }
    ).round(3),
    hide_index=True,
    use_container_width=True,
)
st.caption(
    "Affinity is mean-centred: positive means the segment rates that genre above its own average. "
    "Entropy is Shannon entropy over the genre mix, so a low value marks a specialist segment."
)

st.divider()
st.subheader("Genre profile of each segment")
matrix = service.cluster_genre_matrix()
fig, ax = plt.subplots(figsize=(10, 3.6))
im = ax.imshow(matrix.values, aspect="auto", cmap="RdBu_r", vmin=-0.6, vmax=0.6)
ax.set_xticks(range(matrix.shape[1]))
ax.set_xticklabels(matrix.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(matrix.shape[0]))
ax.set_yticklabels([service.audience.label_for(int(c)) for c in matrix.index], fontsize=8)
fig.colorbar(im, ax=ax, label="mean centred affinity")
st.pyplot(fig)

st.divider()
st.subheader("Explore one segment")
cluster_id = st.selectbox(
    "Segment",
    [int(c) for c in summary["cluster"]],
    format_func=lambda c: service.audience.label_for(c),
)
members = service.cluster_members(cluster_id)
m1, m2, m3 = st.columns(3)
m1.metric("Users", len(members))
m2.metric("Share of audience", f"{len(members)/len(service.cluster_labels)*100:.1f}%")
member_frame = service.user_frame.loc[members]
m3.metric("Mean ratings per user", f"{member_frame['rating_count'].mean():.0f}")

st.write("Films this segment rates highest (at least 5 ratings from the segment):")
st.dataframe(
    service.top_movies_for_cluster(cluster_id, k=10).rename(
        columns={
            "title": "Title",
            "genres": "Genres",
            "release_year": "Year",
            "cluster_mean_rating": "Segment mean",
            "cluster_rating_count": "Segment ratings",
        }
    )[["Title", "Genres", "Year", "Segment mean", "Segment ratings"]].round(2),
    hide_index=True,
    use_container_width=True,
)

st.divider()
st.subheader("Where a specific user sits")
user_id = st.number_input(
    "User id", min_value=int(service.user_ids.min()), max_value=int(service.user_ids.max()),
    value=int(service.user_ids.min()), step=1,
)
cluster = service.user_cluster(int(user_id))
if cluster is None:
    st.error("That user is not in the dataset.")
else:
    st.success(f"User {user_id} belongs to **{service.audience.label_for(cluster)}**.")
    row = service.user_frame.loc[int(user_id)]
    st.write(
        f"Training ratings: **{int(row['rating_count'])}**, their mean rating "
        f"**{row['user_mean_rating']:.2f}**, genre entropy **{row['genre_entropy']:.2f}**."
    )
footer()
