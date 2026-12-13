"""A thin service layer between the saved models and the Streamlit app.

The app must never contain recommendation logic of its own: every score it shows
comes from a model that was fitted in ``src/train_all.py`` and loaded here. That
is what keeps the app's output identical to the numbers in the report, and what
makes "real model inference only" true rather than a claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config
from .features import build_genre_space
from .preprocessing import Index, build_index


class ModelNotTrainedError(RuntimeError):
    """Raised when the app is opened before the pipeline has been run."""


@dataclass
class Recommendation:
    movie_id: int
    title: str
    genres: str
    release_year: float | None
    predicted_rating: float
    rank_score: float
    popularity: int


class CineMindService:
    """Loaded models plus the query helpers the seven app pages need."""

    ALGORITHMS = {
        "user_cf": "User-Based CF",
        "item_cf": "Item-Based CF",
        "content": "Genre Content-Based",
        "popularity": "Popularity (baseline)",
    }

    def __init__(self, bundle_path=None):
        path = bundle_path or config.MODEL_BUNDLE
        if not path.exists():
            raise ModelNotTrainedError(
                f"No trained models found at {path}. Run `python -m src.train_all` first."
            )
        bundle = joblib.load(path)
        self.bundle = bundle
        self.models = {
            "user_cf": bundle["user_cf"],
            "item_cf": bundle["item_cf"],
            "content": bundle["content"],
            "popularity": bundle["baseline_popularity"],
        }
        self.metrics = bundle["metrics"]
        self.item_frame = bundle["item_frame"]
        self.user_frame = bundle["user_frame"]
        self.genre_matrix = bundle["genre_matrix"]
        self.profile = bundle["profile"]
        self.means = bundle["means"]
        self.cluster_labels = bundle["cluster_labels"]
        self.audience = bundle["audience"]
        self.best_params = bundle["best_params"]
        self.global_mean = bundle["global_mean"]
        self.user_ids = np.asarray(bundle["user_ids"])
        self.movie_ids = np.asarray(bundle["movie_ids"])
        self.index: Index = Index(
            user_ids=self.user_ids,
            movie_ids=self.movie_ids,
            user_to_idx={int(u): i for i, u in enumerate(self.user_ids)},
            idx_to_user={i: int(u) for i, u in enumerate(self.user_ids)},
            movie_to_idx={int(m): i for i, m in enumerate(self.movie_ids)},
            idx_to_movie={i: int(m) for i, m in enumerate(self.movie_ids)},
        )
        catalogue = self.item_frame.reset_index().rename(columns={"index": "movieId"})
        if "movieId" not in catalogue.columns:
            catalogue.insert(0, "movieId", self.movie_ids)
        if "genre_list" not in catalogue.columns:
            catalogue["genre_list"] = catalogue["genres"].apply(
                lambda g: [] if g == "(no genres listed)" else str(g).split("|")
            )
        self.genre_space = build_genre_space(catalogue, self.index)
        self._genre_dense = self.genre_matrix.toarray().astype(np.float64)
        self._build_movie_table()

    # ------------------------------------------------------------ catalogue
    def _build_movie_table(self) -> None:
        frame = self.item_frame.copy()
        frame.insert(0, "movieId", frame.index)
        frame = frame.reset_index(drop=True)
        frame["release_year"] = frame["release_year"].fillna(0).astype(int)
        self.movies = frame

    def movie_row(self, movie_id: int) -> pd.Series | None:
        match = self.movies[self.movies["movieId"] == int(movie_id)]
        return match.iloc[0] if len(match) else None

    def search_movies(self, query: str, limit: int = 20) -> pd.DataFrame:
        q = (query or "").strip()
        if not q:
            return self.movies.head(0)
        mask = self.movies["title"].str.contains(q, case=False, na=False, regex=False)
        return self.movies[mask].head(limit)

    def genres(self) -> list[str]:
        return [c.replace("genre_", "").replace("_", "-") for c in self.genre_space.columns]

    def movie_titles(self, movie_ids) -> pd.DataFrame:
        ids = [int(m) for m in movie_ids]
        out = self.movies[self.movies["movieId"].isin(ids)][
            ["movieId", "title", "genres", "release_year", "item_rating_count", "bayesian_score"]
        ].copy()
        order = {m: i for i, m in enumerate(ids)}
        out["_order"] = out["movieId"].map(order)
        return out.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    # ------------------------------------------------------------ inference
    def _seen(self, user_id: int) -> set[int]:
        model = self.models["user_cf"]
        return set(model.seen.get(int(user_id), set()))

    def recommend(
        self,
        user_id: int,
        algorithm: str = "item_cf",
        k: int = config.TOP_K,
        exclude: set[int] | None = None,
    ) -> list[Recommendation]:
        """Top-k for an existing user, straight from the fitted model matrices."""
        if algorithm not in self.models:
            raise ValueError(f"Unknown algorithm '{algorithm}'. Choose from {list(self.models)}")
        if int(user_id) not in self.index.user_to_idx:
            raise KeyError(f"User {user_id} is not in the dataset.")
        if k < 1 or k > config.MAX_RECOMMENDATIONS:
            raise ValueError(f"k must be between 1 and {config.MAX_RECOMMENDATIONS}.")

        model = self.models[algorithm]
        u = self.index.user_to_idx[int(user_id)]
        rating_row = model.rating_matrix()[u].astype(np.float64)
        score_row = model.ranking_matrix()[u].astype(np.float64)
        blocked = self._seen(int(user_id)) | set(exclude or set())

        order = np.argsort(-score_row)
        out: list[Recommendation] = []
        for idx in order:
            movie_id = int(self.index.idx_to_movie[int(idx)])
            if movie_id in blocked:
                continue
            row = self.movie_row(movie_id)
            out.append(
                Recommendation(
                    movie_id=movie_id,
                    title=str(row["title"]) if row is not None else str(movie_id),
                    genres=str(row["genres"]) if row is not None else "",
                    release_year=float(row["release_year"]) if row is not None else None,
                    predicted_rating=float(rating_row[idx]),
                    rank_score=float(score_row[idx]),
                    popularity=int(row["item_rating_count"]) if row is not None else 0,
                )
            )
            if len(out) >= k:
                break
        return out

    def similar_movies(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        return self.models["item_cf"].similar_items(int(movie_id), k)

    def neighbours(self, user_id: int, k: int = 10) -> list[tuple[int, float]]:
        return self.models["user_cf"].neighbours(int(user_id), k)

    # ---------------------------------------------------------- cold start
    def profile_from_ratings(self, ratings: dict[int, float]) -> np.ndarray:
        """Genre affinity profile for a user the model has never seen.

        Identical arithmetic to training: take the user's own mean, subtract it
        from each rating, and average the deviation per genre. A single rating
        therefore contributes nothing (it equals its own mean), which is the
        honest behaviour rather than a fabricated preference.
        """
        if not ratings:
            raise ValueError("At least one rating is needed to build a profile.")
        for movie_id, value in ratings.items():
            if int(movie_id) not in self.index.movie_to_idx:
                raise ValueError(f"Movie {movie_id} is not in the catalogue.")
            if not (0.5 <= float(value) <= 5.0):
                raise ValueError("Ratings must be between 0.5 and 5.0 stars.")
        mean = float(np.mean(list(ratings.values())))
        sums = np.zeros(len(self.genre_space.columns))
        counts = np.zeros(len(self.genre_space.columns))
        for movie_id, value in ratings.items():
            g = self._genre_dense[self.index.movie_to_idx[int(movie_id)]]
            sums += g * (float(value) - mean)
            counts += g
        with np.errstate(invalid="ignore", divide="ignore"):
            profile = np.where(counts > 0, sums / counts, 0.0)
        return np.nan_to_num(profile, nan=0.0, posinf=0.0, neginf=0.0)

    def recommend_cold(
        self, ratings: dict[int, float], k: int = config.TOP_K
    ) -> list[Recommendation]:
        """Content-based recommendations for a user with no history in the data."""
        if len(ratings) < config.MIN_RATINGS_FOR_PERSONALISATION:
            raise ValueError(
                f"Rate at least {config.MIN_RATINGS_FOR_PERSONALISATION} films so the "
                "profile carries signal."
            )
        profile = self.profile_from_ratings(ratings)
        content = self.models["content"]
        pairs = content.recommend_for_profile(profile, k=k, exclude=set(ratings))
        out = []
        for rank, (movie_id, score) in enumerate(pairs):
            row = self.movie_row(movie_id)
            rating = float(self.means.mean()) + content.alpha * float(score)
            out.append(
                Recommendation(
                    movie_id=movie_id,
                    title=str(row["title"]) if row is not None else str(movie_id),
                    genres=str(row["genres"]) if row is not None else "",
                    release_year=float(row["release_year"]) if row is not None else None,
                    predicted_rating=float(np.clip(rating, 0.5, 5.0)),
                    rank_score=float(score),
                    popularity=int(row["item_rating_count"]) if row is not None else 0,
                )
            )
        return out

    # ------------------------------------------------------------ audience
    def user_cluster(self, user_id: int) -> int | None:
        if int(user_id) not in self.index.user_to_idx:
            return None
        return int(self.cluster_labels.loc[int(user_id)])

    def cluster_summary(self) -> pd.DataFrame:
        profiles = self.audience.cluster_profiles.copy()
        labels = self.cluster_labels
        extra = []
        for cluster_id in profiles["cluster"]:
            members = labels[labels == cluster_id].index
            rows = self.user_frame.loc[members]
            extra.append(
                {
                    "cluster": int(cluster_id),
                    "mean_rating": float(rows["user_mean_rating"].mean()),
                    "mean_activity": float(rows["rating_count"].mean()),
                    "mean_entropy": float(rows["genre_entropy"].mean()),
                }
            )
        return profiles.merge(pd.DataFrame(extra), on="cluster", how="left")

    def cluster_genre_matrix(self) -> pd.DataFrame:
        labels = self.cluster_labels
        frame = self.user_frame.copy()
        pref_cols = [c for c in frame.columns if c.startswith("pref_")]
        frame["cluster"] = labels
        grouped = frame.groupby("cluster")[pref_cols].mean()
        grouped.columns = [c.replace("pref_", "").replace("_", " ") for c in grouped.columns]
        return grouped

    def cluster_members(self, cluster_id: int) -> list[int]:
        return [int(u) for u in self.cluster_labels[self.cluster_labels == cluster_id].index]

    def top_movies_for_cluster(self, cluster_id: int, k: int = 10) -> pd.DataFrame:
        """Films this segment rated most often and most highly."""
        members = set(self.cluster_members(cluster_id))
        train = self._train_frame()
        subset = train[train["userId"].isin(members)]
        stats = (
            subset.groupby("movieId")["rating"]
            .agg(["count", "mean"])
            .query("count >= 5")
            .sort_values(["mean", "count"], ascending=False)
            .head(k)
        )
        out = self.movie_titles(stats.index)
        out["cluster_mean_rating"] = stats["mean"].to_numpy()
        out["cluster_rating_count"] = stats["count"].to_numpy()
        return out

    @lru_cache(maxsize=1)
    def _train_frame(self) -> pd.DataFrame:
        return pd.read_csv(config.TRAIN_DF)

    # ------------------------------------------------------------ metrics
    def metrics_table(self) -> pd.DataFrame:
        rows = []
        for key, payload in self.metrics["models"].items():
            row = {"key": key}
            row.update(payload["test"])
            rows.append(row)
        return pd.DataFrame(rows)

    def dataset_facts(self) -> dict:
        return dict(self.metrics.get("dataset", {}))


@lru_cache(maxsize=1)
def get_service() -> CineMindService:
    """Load the models once per Streamlit session/process."""
    return CineMindService()
