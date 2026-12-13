"""Raw data loading with explicit schema validation.

The loader never mutates the raw files. Everything downstream receives a copy,
so a bad cleaning step can always be traced back to the untouched source.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config

RATING_COLUMNS = ["userId", "movieId", "rating", "timestamp"]
MOVIE_COLUMNS = ["movieId", "title", "genres"]
TAG_COLUMNS = ["userId", "movieId", "tag", "timestamp"]
LINK_COLUMNS = ["movieId", "imdbId", "tmdbId"]


class DataValidationError(ValueError):
    """Raised when a source file is missing or does not match the expected schema."""


@dataclass
class RawData:
    ratings: pd.DataFrame
    movies: pd.DataFrame
    tags: pd.DataFrame
    links: pd.DataFrame

    def summary(self) -> dict:
        return {
            "n_ratings": int(len(self.ratings)),
            "n_movies": int(self.movies["movieId"].nunique()),
            "n_users": int(self.ratings["userId"].nunique()),
            "n_tags": int(len(self.tags)),
            "n_rated_movies": int(self.ratings["movieId"].nunique()),
            "rating_min": float(self.ratings["rating"].min()),
            "rating_max": float(self.ratings["rating"].max()),
        }


def _require(path: Path, columns: list[str], name: str) -> pd.DataFrame:
    if not Path(path).exists():
        raise DataValidationError(
            f"{name} not found at {path}. Expected the MovieLens ml-latest-small "
            f"CSV files in {config.DATA_DIR}."
        )
    df = pd.read_csv(path)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise DataValidationError(f"{name} is missing required columns: {missing}")
    if df.empty:
        raise DataValidationError(f"{name} is empty: {path}")
    return df


def load_raw(data_dir: Path | None = None) -> RawData:
    """Load the four MovieLens tables and validate their schemas."""
    base = Path(data_dir) if data_dir is not None else config.DATA_DIR
    ratings = _require(base / "ratings.csv", RATING_COLUMNS, "ratings.csv")
    movies = _require(base / "movies.csv", MOVIE_COLUMNS, "movies.csv")
    tags = _require(base / "tags.csv", TAG_COLUMNS, "tags.csv")
    links = _require(base / "links.csv", LINK_COLUMNS, "links.csv")

    for df, cols in ((ratings, RATING_COLUMNS), (movies, MOVIE_COLUMNS),
                     (tags, TAG_COLUMNS), (links, LINK_COLUMNS)):
        df.columns = [c.strip() for c in df.columns]

    if not ratings["rating"].between(0.5, 5.0).all():
        raise DataValidationError("ratings.csv contains values outside the 0.5-5.0 star scale.")
    if ratings.duplicated(["userId", "movieId"]).any():
        # MovieLens ml-latest-small has no duplicate (user, movie) pairs. If a
        # future drop introduces them, fail loudly instead of silently averaging.
        raise DataValidationError("ratings.csv contains duplicate (userId, movieId) pairs.")

    return RawData(ratings=ratings, movies=movies, tags=tags, links=links)
