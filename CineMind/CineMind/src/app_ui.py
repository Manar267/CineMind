"""Shared UI helpers for the Streamlit app."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from . import config
from .service import CineMindService, ModelNotTrainedError, get_service


@st.cache_resource(show_spinner="Loading CineMind models...")
def load_service() -> CineMindService | None:
    try:
        return get_service()
    except ModelNotTrainedError as exc:
        st.error(str(exc))
        st.info(
            "Open a terminal in the project folder and run:\n\n"
            "```\npython -m src.train_all\n```\n\n"
            "That takes about a minute and writes the model files the app needs."
        )
        return None


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def sidebar_user(service: CineMindService) -> int:
    ids = [int(u) for u in service.user_ids]
    return st.sidebar.selectbox("User", ids, index=0, help="MovieLens user id from the dataset.")


def metrics_json() -> dict:
    if config.METRICS_JSON.exists():
        with open(config.METRICS_JSON) as fh:
            return json.load(fh)
    return {}


def eda_json() -> dict:
    if config.EDA_STATS_JSON.exists():
        with open(config.EDA_STATS_JSON) as fh:
            return json.load(fh)
    return {}


def figure(path_name: str, caption: str = "") -> None:
    path = config.FIGURE_DIR / path_name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Figure {path_name} is missing. Run `python scripts_generate_eda.py`.")


def recommendations_frame(recs) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Title": r.title,
                "Genres": r.genres.replace("|", ", "),
                "Year": int(r.release_year) if r.release_year else None,
                "Predicted stars": round(r.predicted_rating, 2),
                "Rank score": round(r.rank_score, 3),
                "Ratings in data": r.popularity,
            }
            for r in recs
        ]
    )


def footer() -> None:
    st.divider()
    st.caption(
        f"{config.APP_TITLE} - AIE323 Data Mining project. Every number on this page is computed "
        "from the MovieLens ml-latest-small training block and the fitted models in artifacts/."
    )
