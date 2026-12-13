"""Cleaning, temporal splitting and sparse matrix construction.

Design notes that matter for the viva
-------------------------------------
* Cleaning is deliberately conservative. MovieLens ml-latest-small has zero
  duplicate ``(userId, movieId)`` pairs, so no rows are dropped for
  de-duplication. Two different films that happen to share a title string are
  kept as separate items: collapsing them would destroy real interaction
  records and is not supported by the ``links.csv`` evidence (the ids are
  different IMDb titles).
* The split is chronological *within each user* (70 / 15 / 15). A user's oldest
  ratings train the model, the middle block tunes hyper-parameters, and the most
  recent block is touched exactly once, for the final report.
* Every statistic that could carry information about the future (user means,
  item means, genre profiles, the popularity prior) is computed from the
  training block only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from . import config


class CleaningError(ValueError):
    """Raised when cleaned data fails an integrity invariant."""


@dataclass
class CleanedData:
    ratings: pd.DataFrame
    movies: pd.DataFrame
    tags: pd.DataFrame
    report: dict = field(default_factory=dict)


def clean_movies(movies: pd.DataFrame) -> pd.DataFrame:
    """Add parsed title, release year and genre list. Keeps every movie row."""
    out = movies.copy()
    out["title"] = out["title"].astype(str).str.strip()
    out["release_year"] = (
        out["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype("float64")
    )
    out["clean_name"] = (
        out["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()
    )
    out["genres"] = out["genres"].fillna("(no genres listed)").astype(str).str.strip()
    out["genre_list"] = out["genres"].apply(
        lambda g: [] if g in ("(no genres listed)", "") else g.split("|")
    )
    return out


def clean_tags(tags: pd.DataFrame) -> pd.DataFrame:
    out = tags.copy()
    out["tag"] = out["tag"].astype(str).str.lower().str.strip()
    out = out[~out["tag"].isin(["", "nan", "none"])]
    out = out.drop_duplicates(subset=["userId", "movieId", "tag"])
    out["tagged_at"] = pd.to_datetime(out["timestamp"], unit="s", utc=True)
    return out.reset_index(drop=True)


def clean_ratings(ratings: pd.DataFrame, valid_movie_ids: set[int]) -> pd.DataFrame:
    out = ratings.copy()
    out["rating"] = pd.to_numeric(out["rating"], errors="coerce")
    out = out[out["rating"].between(0.5, 5.0)]
    # half-star grid check: (r * 2) must be an integer
    on_grid = np.isclose((out["rating"].to_numpy() * 2) % 1, 0.0)
    out = out[on_grid]
    out = out[out["movieId"].isin(valid_movie_ids)]
    out["rated_at"] = pd.to_datetime(out["timestamp"], unit="s", utc=True)
    return out.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)


def clean_all(raw) -> CleanedData:
    movies = clean_movies(raw.movies)
    tags = clean_tags(raw.tags)
    ratings = clean_ratings(raw.ratings, set(movies["movieId"].astype(int)))

    if ratings.duplicated(["userId", "movieId"]).any():
        raise CleaningError("Duplicate (userId, movieId) pairs survived cleaning.")
    if len(ratings) == 0:
        raise CleaningError("Cleaning removed every rating.")
    if not ratings["rating"].between(0.5, 5.0).all():
        raise CleaningError("Out-of-range ratings survived cleaning.")

    report = {
        "movies_in": int(len(raw.movies)),
        "movies_out": int(len(movies)),
        "ratings_in": int(len(raw.ratings)),
        "ratings_out": int(len(ratings)),
        "tags_in": int(len(raw.tags)),
        "tags_out": int(len(tags)),
        "ratings_dropped": int(len(raw.ratings) - len(ratings)),
        "movies_without_year": int(movies["release_year"].isna().sum()),
        "movies_without_genres": int((movies["genre_list"].apply(len) == 0).sum()),
        "duplicate_title_groups": int(
            movies["title"].duplicated(keep=False).sum()
        ),
        "duplicate_rating_pairs_in_source": int(
            raw.ratings.duplicated(["userId", "movieId"]).sum()
        ),
    }
    return CleanedData(ratings=ratings, movies=movies, tags=tags, report=report)


# --------------------------------------------------------------------------
# Split
# --------------------------------------------------------------------------
@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def report(self) -> dict:
        return {
            "train_ratings": int(len(self.train)),
            "val_ratings": int(len(self.val)),
            "test_ratings": int(len(self.test)),
            "train_users": int(self.train["userId"].nunique()),
            "val_users": int(self.val["userId"].nunique()),
            "test_users": int(self.test["userId"].nunique()),
            "min_train_per_user": int(self.train.groupby("userId").size().min()),
            "min_val_per_user": int(self.val.groupby("userId").size().min()),
            "min_test_per_user": int(self.test.groupby("userId").size().min()),
            "max_train_ts": str(self.train["timestamp"].max()),
            "min_test_ts": str(self.test["timestamp"].min()),
        }


def temporal_split(
    ratings: pd.DataFrame,
    train_fraction: float = config.TRAIN_FRACTION,
    val_fraction: float = config.VAL_FRACTION,
) -> Split:
    """Per-user chronological split.

    Each user's ratings are sorted by timestamp. The oldest ``train_fraction``
    become training data, the next block is validation, and the newest block is
    the test set. Every user keeps at least one validation and one test rating so
    ranking metrics are defined for all 610 users.
    """
    if not 0 < train_fraction < 1 or not 0 <= val_fraction < 1:
        raise ValueError("Split fractions must lie in (0, 1).")
    if train_fraction + val_fraction >= 1:
        raise ValueError("train + val fractions must leave room for a test set.")

    ordered = ratings.sort_values(["userId", "timestamp", "movieId"]).copy()
    train_parts, val_parts, test_parts = [], [], []

    for _, group in ordered.groupby("userId", sort=True):
        n = len(group)
        n_test = max(1, int(round(n * (1.0 - train_fraction - val_fraction))))
        n_val = max(1, int(round(n * val_fraction)))
        n_train = n - n_val - n_test
        if n_train < 1:  # extremely short histories: give the model at least one row
            n_train = 1
            n_val = 1
            n_test = n - 2
        train_parts.append(group.iloc[:n_train])
        val_parts.append(group.iloc[n_train:n_train + n_val])
        test_parts.append(group.iloc[n_train + n_val:])

    train = pd.concat(train_parts).sort_values(["userId", "timestamp"]).reset_index(drop=True)
    val = pd.concat(val_parts).sort_values(["userId", "timestamp"]).reset_index(drop=True)
    test = pd.concat(test_parts).sort_values(["userId", "timestamp"]).reset_index(drop=True)

    if set(train["userId"]) != set(test["userId"]):
        raise CleaningError("Split lost users: every user must appear in train and test.")
    if len(train) + len(val) + len(test) != len(ratings):
        raise CleaningError("Split lost ratings.")
    return Split(train=train, val=val, test=test)


# --------------------------------------------------------------------------
# Index + matrices
# --------------------------------------------------------------------------
@dataclass
class Index:
    user_ids: np.ndarray
    movie_ids: np.ndarray
    user_to_idx: dict
    idx_to_user: dict
    movie_to_idx: dict
    idx_to_movie: dict

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_movies(self) -> int:
        return len(self.movie_ids)


def build_index(movies: pd.DataFrame, ratings: pd.DataFrame) -> Index:
    """Item index spans the whole catalog so cold items stay rankable."""
    user_ids = np.sort(ratings["userId"].unique())
    movie_ids = np.sort(movies["movieId"].unique())
    user_to_idx = {int(u): i for i, u in enumerate(user_ids)}
    movie_to_idx = {int(m): i for i, m in enumerate(movie_ids)}
    return Index(
        user_ids=user_ids,
        movie_ids=movie_ids,
        user_to_idx=user_to_idx,
        idx_to_user={i: int(u) for u, i in user_to_idx.items()},
        movie_to_idx=movie_to_idx,
        idx_to_movie={i: int(m) for m, i in movie_to_idx.items()},
    )


def to_matrix(df: pd.DataFrame, index: Index, values: np.ndarray | None = None) -> sparse.csr_matrix:
    rows = df["userId"].map(index.user_to_idx).to_numpy()
    cols = df["movieId"].map(index.movie_to_idx).to_numpy()
    if np.isnan(rows).any() or np.isnan(cols).any():
        raise CleaningError("Ratings reference ids that are not in the index.")
    data = df["rating"].to_numpy(dtype=np.float64) if values is None else values
    mat = sparse.csr_matrix(
        (data, (rows.astype(int), cols.astype(int))),
        shape=(index.n_users, index.n_movies),
    )
    return mat


def user_means(train: pd.DataFrame, index: Index) -> np.ndarray:
    """Per-user training mean; falls back to the global mean for unseen users."""
    global_mean = float(train["rating"].mean())
    means = train.groupby("userId")["rating"].mean().reindex(index.user_ids)
    return means.fillna(global_mean).to_numpy(dtype=np.float64)


def centre_by_user(mat: sparse.csr_matrix, means: np.ndarray) -> sparse.csr_matrix:
    """Subtract each user's mean from their observed entries only.

    Unobserved cells stay 0, which is the neutral value the similarity formulas
    expect. Explicit zeros created by a rating exactly equal to the user mean are
    dropped so they do not inflate the stored-nonzero count.
    """
    coo = mat.tocoo()
    data = coo.data.astype(np.float64) - means[coo.row]
    out = sparse.csr_matrix((data, (coo.row, coo.col)), shape=mat.shape)
    out.eliminate_zeros()
    return out


def sparsity(mat: sparse.spmatrix) -> float:
    total = mat.shape[0] * mat.shape[1]
    return 1.0 - (mat.nnz / total)
