"""Baselines: the two numbers any real recommender has to beat.

1. ``GlobalMeanBaseline``  predicts the training average for every user/item
   pair. It ignores who the user is and what the film is. Any model that cannot
   beat it is not learning anything useful.
2. ``PopularityBaseline``  ranks films by the damped popularity score
   (Bayesian average). It is the standard "most popular" shelf and it is a hard
   baseline for ranking metrics because it is genuinely good at being clicked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..preprocessing import Index


class GlobalMeanBaseline:
    name = "Global Mean"
    kind = "baseline"

    def __init__(self) -> None:
        self.global_mean: float = 0.0
        self.index: Index | None = None

    def fit(self, train: pd.DataFrame, index: Index) -> "GlobalMeanBaseline":
        self.index = index
        self.global_mean = float(train["rating"].mean())
        return self

    def rating_matrix(self) -> np.ndarray:
        assert self.index is not None, "fit() first"
        return np.full((self.index.n_users, self.index.n_movies), self.global_mean, dtype=np.float32)

    def ranking_matrix(self) -> np.ndarray:
        # No signal: every catalogue item ties. Ranking is arbitrary by design.
        return np.zeros((self.index.n_users, self.index.n_movies), dtype=np.float32)

    def predict(self, user_id: int, movie_id: int) -> float:
        return float(self.global_mean)

    def recommend(self, user_id: int, k: int = 10, exclude: set[int] | None = None) -> list[tuple[int, float]]:
        return []


class PopularityBaseline:
    name = "Popularity"
    kind = "baseline"

    def __init__(self) -> None:
        self.scores: np.ndarray | None = None
        self.index: Index | None = None
        self.global_mean: float = 0.0
        self.seen: dict[int, set[int]] = {}

    def fit(self, train: pd.DataFrame, index: Index, item_features: pd.DataFrame | None = None) -> "PopularityBaseline":
        self.index = index
        self.global_mean = float(train["rating"].mean())
        if item_features is not None and "bayesian_score" in item_features.columns:
            scores = item_features.reindex(index.movie_ids)["bayesian_score"].to_numpy(dtype=np.float32)
        else:
            counts = train.groupby("movieId")["rating"].agg(["count", "mean"]).reindex(index.movie_ids)
            counts["count"] = counts["count"].fillna(0)
            counts["mean"] = counts["mean"].fillna(self.global_mean)
            m = float(counts["count"].quantile(0.75)) or 1.0
            v = counts["count"].to_numpy(dtype=float)
            r = counts["mean"].to_numpy(dtype=float)
            scores = ((v / (v + m)) * r + (m / (v + m)) * self.global_mean).astype(np.float32)
        self.scores = np.asarray(scores, dtype=np.float32)
        self.seen = {int(u): set(g["movieId"].astype(int)) for u, g in train.groupby("userId")}
        return self

    def rating_matrix(self) -> np.ndarray:
        assert self.index is not None
        return np.full((self.index.n_users, self.index.n_movies), self.global_mean, dtype=np.float32)

    def ranking_matrix(self) -> np.ndarray:
        assert self.scores is not None
        return np.tile(self.scores, (self.index.n_users, 1))

    def predict(self, user_id: int, movie_id: int) -> float:
        return float(self.global_mean)

    def recommend(self, user_id: int, k: int = 10, exclude: set[int] | None = None) -> list[tuple[int, float]]:
        assert self.index is not None and self.scores is not None
        if user_id not in self.index.user_to_idx:
            raise KeyError(f"Unknown user id {user_id}")
        blocked = set(self.seen.get(int(user_id), set()))
        if exclude:
            blocked |= set(exclude)
        order = np.argsort(-self.scores)
        out: list[tuple[int, float]] = []
        for idx in order:
            movie_id = int(self.index.idx_to_movie[int(idx)])
            if movie_id in blocked:
                continue
            out.append((movie_id, float(self.scores[idx])))
            if len(out) >= k:
                break
        return out
