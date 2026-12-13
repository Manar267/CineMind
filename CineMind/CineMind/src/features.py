"""Feature engineering: genre encoding, user preference profiles, item priors.

Leakage rules enforced here
---------------------------
* Genre flags come from ``movies.csv`` (catalogue metadata, not behaviour), so
  they may be built from the whole catalogue.
* User genre preference, user activity statistics and item rating statistics are
  computed from the **training block only**.
* Free-text tags are user behaviour. A tag is only used if it was written on or
  before that user's last training timestamp, so no validation or test activity
  can shape the item representation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from . import config
from .preprocessing import Index


@dataclass
class GenreSpace:
    matrix: sparse.csr_matrix          # n_movies x n_genres (binary)
    columns: list[str]
    encoder: MultiLabelBinarizer
    movie_ids: np.ndarray

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.matrix.toarray().astype(np.int8),
            index=self.movie_ids,
            columns=self.columns,
        )


def build_genre_space(movies: pd.DataFrame, index: Index) -> GenreSpace:
    """Binary genre indicators aligned to the catalogue index order."""
    ordered = movies.set_index("movieId").reindex(index.movie_ids)
    encoder = MultiLabelBinarizer()
    matrix = encoder.fit_transform(ordered["genre_list"])
    columns = [f"genre_{g.lower().replace('-', '_').replace(' ', '_')}" for g in encoder.classes_]
    return GenreSpace(
        matrix=sparse.csr_matrix(matrix.astype(np.int8)),
        columns=columns,
        encoder=encoder,
        movie_ids=index.movie_ids,
    )


def build_content_matrix(
    movies: pd.DataFrame,
    tags: pd.DataFrame,
    train: pd.DataFrame,
    index: Index,
    min_df: int = 2,
    max_features: int = 1000,
) -> tuple[sparse.csr_matrix, TfidfVectorizer, int]:
    """TF-IDF over genres + training-safe tags. Returns (matrix, vectoriser, tags_used)."""
    last_train_ts = train.groupby("userId")["timestamp"].max().rename("max_train_ts")
    safe_tags = tags.merge(last_train_ts, on="userId", how="inner")
    safe_tags = safe_tags[safe_tags["timestamp"] <= safe_tags["max_train_ts"]]
    tag_text = safe_tags.groupby("movieId")["tag"].apply(lambda s: " ".join(sorted(set(s))))

    ordered = movies.set_index("movieId").reindex(index.movie_ids)
    corpus = (
        ordered["genre_list"].apply(lambda gs: " ".join(gs)).str.replace("-", " ", regex=False)
        + " "
        + ordered.index.map(tag_text).fillna("")
    ).str.strip()

    vectoriser = TfidfVectorizer(min_df=min_df, max_features=max_features, ngram_range=(1, 2))
    matrix = vectoriser.fit_transform(corpus)
    return sparse.csr_matrix(matrix), vectoriser, int(len(safe_tags))


def user_genre_profile(
    train: pd.DataFrame,
    index: Index,
    genre_space: GenreSpace,
    user_means: np.ndarray,
) -> np.ndarray:
    """Mean-centred genre affinity per user, shape (n_users, n_genres).

    A positive value means "this user rates films of this genre above their own
    average", which removes the generous/strict rater bias that a raw mean would
    keep. It is the clustering input and the content-filtering signal.
    """
    rows = train["userId"].map(index.user_to_idx).to_numpy()
    cols = train["movieId"].map(index.movie_to_idx).to_numpy()
    centred = train["rating"].to_numpy(dtype=np.float64) - user_means[rows]

    genre = genre_space.matrix.tocsr()
    sums = np.zeros((index.n_users, genre.shape[1]))
    counts = np.zeros((index.n_users, genre.shape[1]))

    for u_idx, m_idx, value in zip(rows, cols, centred):
        g = genre[m_idx].toarray().ravel()
        sums[u_idx] += g * value
        counts[u_idx] += g

    with np.errstate(invalid="ignore", divide="ignore"):
        profile = np.where(counts > 0, sums / counts, 0.0)
    return np.nan_to_num(profile, nan=0.0, posinf=0.0, neginf=0.0)


def user_genre_mix(
    train: pd.DataFrame,
    index: Index,
    genre_space: GenreSpace,
) -> pd.DataFrame:
    """Share of each genre in a user's watched history, rows sum to 1.

    This is the clustering view. It is size-normalised, so it separates taste
    ("watches mostly horror") from volume ("watches a lot"), which a raw count
    would not. Measured on the training block, this representation gives a
    higher silhouette score than the mean-centred affinity view (see the report),
    which is why K-Means is fitted on it.
    """
    counts = np.zeros((index.n_users, genre_space.matrix.shape[1]))
    rows = train["userId"].map(index.user_to_idx).to_numpy()
    cols = train["movieId"].map(index.movie_to_idx).to_numpy()
    genre = genre_space.matrix.tocsr()
    for u_idx, m_idx in zip(rows, cols):
        counts[u_idx] += genre[m_idx].toarray().ravel()
    totals = counts.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    mix = counts / totals
    frame = pd.DataFrame(mix, index=index.user_ids)
    frame.columns = [c.replace("genre_", "mix_") for c in genre_space.columns]
    return frame


def user_feature_frame(
    train: pd.DataFrame,
    movies: pd.DataFrame,
    index: Index,
    genre_space: GenreSpace,
    profile: np.ndarray,
    user_means: np.ndarray,
) -> pd.DataFrame:
    """User-level behavioural features used for audience mining."""
    enriched = train.merge(
        movies.set_index("movieId")[["release_year"]], left_on="movieId", right_index=True, how="left"
    )
    enriched["rating_year"] = enriched["rated_at"].dt.year
    enriched["movie_age"] = (enriched["rating_year"] - enriched["release_year"]).clip(lower=0)

    grouped = enriched.groupby("userId")
    features = pd.DataFrame(index=index.user_ids)
    features["rating_count"] = grouped.size()
    features["user_mean_rating"] = grouped["rating"].mean()
    features["user_rating_std"] = grouped["rating"].std().fillna(0.0)
    features["log_rating_count"] = np.log1p(features["rating_count"])
    features["avg_release_year"] = grouped["release_year"].mean()
    features["std_release_year"] = grouped["release_year"].std().fillna(0.0)
    features["avg_movie_age"] = grouped["movie_age"].mean()
    features["active_span_days"] = (grouped["timestamp"].max() - grouped["timestamp"].min()) / 86400.0
    features["mean_rating_gap"] = features["user_mean_rating"] - float(train["rating"].mean())

    # Shannon entropy over the genre mix the user actually watches
    counts = np.zeros((index.n_users, genre_space.matrix.shape[1]))
    rows = train["userId"].map(index.user_to_idx).to_numpy()
    cols = train["movieId"].map(index.movie_to_idx).to_numpy()
    genre = genre_space.matrix.tocsr()
    for u_idx, m_idx in zip(rows, cols):
        counts[u_idx] += genre[m_idx].toarray().ravel()
    probs = counts / np.clip(counts.sum(axis=1, keepdims=True), 1, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(probs > 0, np.log2(np.where(probs > 0, probs, 1)), 0.0)
    features["genre_entropy"] = -(probs * logp).sum(axis=1)

    # Preferences are already mean-centred, so they carry the sign of affinity.
    pref = pd.DataFrame(profile, index=index.user_ids)
    pref.columns = [c.replace("genre_", "pref_") for c in genre_space.columns]
    out = pd.concat([features, pref], axis=1)
    return out


def item_feature_frame(
    train: pd.DataFrame,
    movies: pd.DataFrame,
    index: Index,
    global_mean: float,
) -> tuple[pd.DataFrame, float]:
    """Item statistics plus the damped (Bayesian) popularity score.

    score = v/(v+m) * R + m/(v+m) * C
    which pulls a film with two 5-star ratings back toward the catalogue mean.
    """
    stats = train.groupby("movieId").agg(
        item_rating_count=("rating", "count"),
        item_mean_rating=("rating", "mean"),
        item_rating_std=("rating", "std"),
    )
    stats["item_rating_std"] = stats["item_rating_std"].fillna(0.0)
    stats = stats.reindex(index.movie_ids)
    stats["item_rating_count"] = stats["item_rating_count"].fillna(0).astype(int)
    stats["item_mean_rating"] = stats["item_mean_rating"].fillna(global_mean)
    stats["item_rating_std"] = stats["item_rating_std"].fillna(0.0)

    m = float(stats.loc[stats["item_rating_count"] > 0, "item_rating_count"]
              .quantile(config.BAYES_M_QUANTILE))
    v = stats["item_rating_count"].to_numpy(dtype=float)
    r = stats["item_mean_rating"].to_numpy(dtype=float)
    stats["bayesian_score"] = (v / (v + m)) * r + (m / (v + m)) * global_mean
    stats["bayesian_score"] = stats["bayesian_score"].fillna(global_mean)

    meta = movies.set_index("movieId").reindex(index.movie_ids)
    out = pd.concat([meta[["title", "genres", "clean_name", "release_year", "genre_list"]], stats], axis=1)
    return out, m


def scale_user_features(user_frame: pd.DataFrame) -> tuple[np.ndarray, StandardScaler, list[str]]:
    """Standardise user features for clustering (fit on the training population)."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(user_frame.to_numpy(dtype=np.float64))
    return scaled, scaler, list(user_frame.columns)


def reduce_user_features(scaled: np.ndarray, n_components: int = 10) -> tuple[np.ndarray, TruncatedSVD]:
    n_components = min(n_components, scaled.shape[1] - 1, scaled.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=config.RANDOM_STATE)
    return svd.fit_transform(scaled), svd
