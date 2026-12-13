"""Genre-based content filtering.

This is the cold-start answer. It never looks at another user's ratings: it
compares a film's genre vector with the genres a person actually rewards, so a
film with zero ratings can still be ranked, and a brand-new user with three
ratings still gets something sensible.

The user profile is the mean-centred genre affinity from ``features.py``. A
cosine between that profile and the binary genre vector of a film gives the
match score; a damped popularity prior breaks ties between equally well-matched
films and keeps the shelf from being filled with obscure titles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..features import GenreSpace
from ..preprocessing import Index


class GenreContentFilter:
    name = "Genre Content-Based"
    kind = "content"

    def __init__(self, alpha: float = 1.0, prior_weight: float = 0.25) -> None:
        self.alpha = float(alpha)              # scale of the genre signal in rating units
        self.prior_weight = float(prior_weight)
        self.index: Index | None = None
        self.means: np.ndarray | None = None
        self.profile: np.ndarray | None = None
        self.genre_matrix: np.ndarray | None = None
        self.prior: np.ndarray | None = None
        self.seen: dict[int, set[int]] = {}
        self._cosine: np.ndarray | None = None

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        train: pd.DataFrame,
        index: Index,
        means: np.ndarray,
        profile: np.ndarray,
        genre_space: GenreSpace,
        item_features: pd.DataFrame | None = None,
    ) -> "GenreContentFilter":
        self.index = index
        self.means = means.astype(np.float64)
        self.profile = profile.astype(np.float64)
        self.genre_matrix = genre_space.matrix.toarray().astype(np.float64)

        if item_features is not None and "bayesian_score" in item_features.columns:
            prior = item_features.reindex(index.movie_ids)["bayesian_score"].to_numpy(dtype=np.float64)
        else:
            prior = np.full(index.n_movies, float(train["rating"].mean()))
        # Map the prior onto [0, 1] so it only ever nudges, never dominates.
        lo, hi = float(np.min(prior)), float(np.max(prior))
        self.prior = (prior - lo) / (hi - lo) if hi > lo else np.zeros_like(prior)

        self.seen = {int(u): set(g["movieId"].astype(int)) for u, g in train.groupby("userId")}
        return self

    # ------------------------------------------------------------ pickling
    def __getstate__(self) -> dict:
        """Drop the cached user x film match matrix; it is rebuilt on first use."""
        state = self.__dict__.copy()
        state["_cosine"] = None
        return state

    # ------------------------------------------------------------- matrices
    def _match(self) -> np.ndarray:
        """Cosine between user genre affinity and film genre vectors."""
        if self._cosine is None:
            assert self.profile is not None and self.genre_matrix is not None
            p = self.profile.copy()
            p_norm = np.linalg.norm(p, axis=1, keepdims=True)
            p_norm[p_norm == 0] = 1.0
            p = p / p_norm

            g = self.genre_matrix.copy()
            g_norm = np.linalg.norm(g, axis=1, keepdims=True)
            g_norm[g_norm == 0] = 1.0
            g = g / g_norm

            self._cosine = np.nan_to_num(p @ g.T, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return self._cosine

    def rating_matrix(self) -> np.ndarray:
        assert self.means is not None
        return np.clip(self.means[:, None] + self.alpha * self._match(), 0.5, 5.0).astype(np.float32)

    def ranking_matrix(self) -> np.ndarray:
        assert self.prior is not None
        return self._match() + self.prior_weight * self.prior[None, :].astype(np.float32)

    # ------------------------------------------------------------ interface
    def predict(self, user_id: int, movie_id: int) -> float:
        assert self.index is not None
        return float(self.rating_matrix()[self.index.user_to_idx[int(user_id)],
                                          self.index.movie_to_idx[int(movie_id)]])

    def recommend(self, user_id: int, k: int = 10, exclude: set[int] | None = None) -> list[tuple[int, float]]:
        assert self.index is not None
        if int(user_id) not in self.index.user_to_idx:
            raise KeyError(f"Unknown user id {user_id}")
        row = self.ranking_matrix()[self.index.user_to_idx[int(user_id)]]
        blocked = set(self.seen.get(int(user_id), set()))
        if exclude:
            blocked |= set(exclude)
        order = np.argsort(-row)
        out: list[tuple[int, float]] = []
        for idx in order:
            movie_id = int(self.index.idx_to_movie[int(idx)])
            if movie_id in blocked:
                continue
            out.append((movie_id, float(row[idx])))
            if len(out) >= k:
                break
        return out

    def recommend_for_profile(
        self, profile: np.ndarray, k: int = 10, exclude: set[int] | None = None
    ) -> list[tuple[int, float]]:
        """Score an arbitrary (e.g. hypothetical) genre profile - used by What-If."""
        assert self.index is not None and self.prior is not None
        p = np.asarray(profile, dtype=np.float64).reshape(1, -1)
        norm = np.linalg.norm(p, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        p = p / norm
        g = self.genre_matrix
        g_norm = np.linalg.norm(g, axis=1, keepdims=True)
        g_norm[g_norm == 0] = 1.0
        scores = (p @ (g / g_norm).T).ravel() + self.prior_weight * self.prior
        blocked = set(exclude or set())
        order = np.argsort(-scores)
        out: list[tuple[int, float]] = []
        for idx in order:
            movie_id = int(self.index.idx_to_movie[int(idx)])
            if movie_id in blocked:
                continue
            out.append((movie_id, float(scores[idx])))
            if len(out) >= k:
                break
        return out
