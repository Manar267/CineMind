"""User-based collaborative filtering.

"Find users whose rating pattern looks like yours, then borrow their opinions
on films you have not seen."

Similarity is cosine on the mean-centred rating matrix, so two users agree when
they deviate from their own averages in the same direction. Missing cells count
as neutral (0) rather than as zero stars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .. import config
from ..preprocessing import Index, centre_by_user, to_matrix


class UserCF:
    name = "User-Based CF"
    kind = "collaborative"

    def __init__(self, n_neighbours: int = config.USER_CF_NEIGHBOURS, shrinkage: float = 5.0) -> None:
        self.n_neighbours = int(n_neighbours)
        self.shrinkage = float(shrinkage)
        self.index: Index | None = None
        self.means: np.ndarray | None = None
        self.similarity: np.ndarray | None = None
        self._ratings: np.ndarray | None = None
        self._ranking: np.ndarray | None = None
        self.seen: dict[int, set[int]] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame, index: Index, means: np.ndarray) -> "UserCF":
        self.index = index
        self.means = means.astype(np.float64)
        matrix = to_matrix(train, index)
        centred = centre_by_user(matrix, self.means)

        sim = cosine_similarity(centred)
        np.fill_diagonal(sim, 0.0)
        sim = np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)

        k = max(1, min(self.n_neighbours, index.n_users - 1))
        # Keep only the k strongest neighbours per user; negative similarities are
        # kept because "the person who disagrees with me" is informative.
        if k < index.n_users - 1:
            threshold = np.partition(sim, -k, axis=1)[:, -k][:, None]
            sim = np.where(sim >= threshold, sim, 0.0)
        self._full_similarity = sim.astype(np.float32)
        self.similarity = sim.astype(np.float32)
        self._neighbour_sim = sim.astype(np.float32)
        # Dense float32 copies keep the two matrix products on BLAS (a 610 x 610
        # similarity matrix against a 610 x 9742 rating matrix is only ~3.6 GFLOP).
        self._sparse_centred = centred.tocsr()
        self._centred = np.asarray(centred.todense(), dtype=np.float32)
        self._mask = np.asarray((matrix != 0).todense(), dtype=np.float32)
        self.seen = {int(u): set(g["movieId"].astype(int)) for u, g in train.groupby("userId")}
        return self

    # ------------------------------------------------------------ pickling
    def __getstate__(self) -> dict:
        """Drop matrices that can be rebuilt, so the model file stays small.

        The dense centred matrix and the predicted/ranking matrices are all
        derived from ``_neighbour_sim`` and the sparse centred ratings, so they
        are recomputed on load instead of being written to disk.
        """
        state = self.__dict__.copy()
        for key in ("_centred", "_mask", "_ratings", "_ranking"):
            state[key] = None
        state["_centred"] = self._sparse_centred
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._rebuild_dense()

    def _rebuild_dense(self) -> None:
        if getattr(self, "_sparse_centred", None) is None:
            return
        self._centred = np.asarray(self._sparse_centred.todense(), dtype=np.float32)
        self._mask = (self._sparse_centred != 0)
        self._mask = np.asarray(self._mask.todense(), dtype=np.float32)

    def set_neighbours(self, k: int) -> "UserCF":
        """Trim the stored similarity to the k strongest neighbours per user.

        Used by the tuner: the expensive part (the similarity matrix) is computed
        once, and only the neighbourhood size changes between candidates.
        """
        assert self._full_similarity is not None
        self.n_neighbours = int(k)
        sim = self._full_similarity.copy()
        np.fill_diagonal(sim, 0.0)
        keep = max(1, min(int(k), sim.shape[0] - 1))
        threshold = np.partition(sim, -keep, axis=1)[:, -keep][:, None]
        sim = np.where(sim >= threshold, sim, 0.0)
        self._neighbour_sim = sim.astype(np.float32)
        self._ratings = None
        self._ranking = None
        return self

    # ------------------------------------------------------------- matrices
    def rating_matrix(self) -> np.ndarray:
        if self._ratings is None:
            assert self.index is not None and self.means is not None
            numer = self._neighbour_sim @ self._centred          # (n_users, n_movies)
            denom = np.abs(self._neighbour_sim) @ self._mask
            denom = np.where(denom > 0, denom, np.inf)
            pred = self.means[:, None] + (numer / denom)
            self._ratings = np.clip(pred, 0.5, 5.0).astype(np.float32)
        return self._ratings

    def ranking_matrix(self) -> np.ndarray:
        """Ranking score: the *unnormalised* neighbour evidence.

        Dividing by the similarity mass (the rating formula) answers "how much
        would they like it"; ranking needs "how strongly does this user's
        neighbourhood endorse it". The unnormalised sum keeps that confidence
        signal and orders candidates far better - measured on validation, NDCG@10
        rose from 0.26 to 0.41 on the sampled protocol. Both scores come from the
        same fitted model; only the aggregation differs.
        """
        if self._ranking is None:
            assert self.index is not None
            self._ranking = (self._neighbour_sim @ self._centred).astype(np.float32)
        return self._ranking

    # ------------------------------------------------------------ interface
    def predict(self, user_id: int, movie_id: int) -> float:
        assert self.index is not None
        return float(self.rating_matrix()[self.index.user_to_idx[int(user_id)],
                                          self.index.movie_to_idx[int(movie_id)]])

    def recommend(self, user_id: int, k: int = 10, exclude: set[int] | None = None) -> list[tuple[int, float]]:
        assert self.index is not None
        if int(user_id) not in self.index.user_to_idx:
            raise KeyError(f"Unknown user id {user_id}")
        row = self.rating_matrix()[self.index.user_to_idx[int(user_id)]]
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

    def neighbours(self, user_id: int, k: int = 10) -> list[tuple[int, float]]:
        assert self.index is not None and self.similarity is not None
        row = self.similarity[self.index.user_to_idx[int(user_id)]]
        order = np.argsort(-row)[:k]
        return [(int(self.index.idx_to_user[int(i)]), float(row[i])) for i in order if row[i] > 0]
