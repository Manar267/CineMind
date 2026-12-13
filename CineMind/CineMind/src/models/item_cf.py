"""Item-based collaborative filtering with adjusted cosine similarity.

"Recommend films that are rated like the films you already liked."

Adjusted cosine subtracts each user's mean before comparing two items, which
removes the fact that some people hand out 5 stars and others top out at 3. It
is the classic Sarwar et al. (2001) formulation and it is what makes the
item-item neighbourhood interpretable: "because you liked X" is a real reason.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .. import config
from ..preprocessing import Index, centre_by_user, to_matrix


class ItemCF:
    name = "Item-Based CF"
    kind = "collaborative"

    def __init__(
        self,
        n_neighbours: int = config.ITEM_CF_NEIGHBOURS,
        top_n_similar: int = config.ITEM_SIM_TOP_N,
        shrinkage: float = 25.0,
    ) -> None:
        self.n_neighbours = int(n_neighbours)
        self.shrinkage = float(shrinkage)
        self.top_n_similar = int(top_n_similar)
        self.index: Index | None = None
        self.means: np.ndarray | None = None
        self.similarity: sparse.csr_matrix | None = None
        self._ratings: np.ndarray | None = None
        self._ranking: np.ndarray | None = None
        self.seen: dict[int, set[int]] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, train: pd.DataFrame, index: Index, means: np.ndarray) -> "ItemCF":
        self.index = index
        self.means = means.astype(np.float64)
        matrix = to_matrix(train, index)
        centred = centre_by_user(matrix, self.means).astype(np.float64)

        # Adjusted cosine: denominator uses each item's own centred energy, so the
        # dot product only sums over users who rated both items.
        norms = np.sqrt(np.asarray(centred.multiply(centred).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0

        sim = (centred.T @ centred).tocsr()
        sim = sim.multiply(1.0 / norms[None, :]).tocsr()
        sim = sim.multiply(1.0 / norms[:, None]).tocsr()
        sim.setdiag(0.0)
        sim.eliminate_zeros()

        # Co-rating counts drive the significance weighting below.
        binary = (matrix != 0).astype(np.float64)
        self._co_counts = (binary.T @ binary).tocsr()
        self._raw_similarity = sim
        self._full_similarity = self._shrink(sim, self.shrinkage)
        self.similarity = self._top_n_per_row(self._full_similarity, self.top_n_similar)
        self._centred = centred.tocsr()
        self._mask = (matrix != 0).astype(np.float64).tocsr()
        self.seen = {int(u): set(g["movieId"].astype(int)) for u, g in train.groupby("userId")}
        return self

    def _shrink(self, sim: sparse.csr_matrix, lam: float) -> sparse.csr_matrix:
        """Significance weighting: sim * n/(n + lambda).

        Two films that share one enthusiastic rater look perfectly similar. With
        ~7 ratings per item in this dataset that happens constantly, so the raw
        cosine is dominated by coincidence. Damping by the co-rating count is the
        standard fix (shrunk cosine) and it moved item-CF's validation NDCG@10
        materially; lambda is tuned on validation.
        """
        if lam <= 0:
            return sim
        co = self._co_counts.tocsr()
        weight = co.copy()
        weight.data = co.data / (co.data + lam)
        weight.setdiag(0.0)
        return sim.multiply(weight).tocsr()

    def set_shrinkage(self, lam: float) -> "ItemCF":
        self.shrinkage = float(lam)
        self._full_similarity = self._shrink(self._raw_similarity, lam)
        self.similarity = self._top_n_per_row(self._full_similarity, self.top_n_similar)
        self._ratings = None
        self._ranking = None
        return self

    @staticmethod
    def _top_n_per_row(sim: sparse.csr_matrix, n: int) -> sparse.csr_matrix:
        """Keep the n largest-magnitude similarities per item."""
        sim = sim.tocsr()
        rows, cols, vals = [], [], []
        for i in range(sim.shape[0]):
            start, end = sim.indptr[i], sim.indptr[i + 1]
            if start == end:
                continue
            data = sim.data[start:end]
            idx = sim.indices[start:end]
            if len(data) > n:
                keep = np.argpartition(-np.abs(data), n)[:n]
                data, idx = data[keep], idx[keep]
            rows.append(np.full(len(data), i))
            cols.append(idx)
            vals.append(data)
        if not rows:
            return sparse.csr_matrix(sim.shape)
        return sparse.csr_matrix(
            (np.concatenate(vals).astype(np.float32),
             np.concatenate(rows).astype(np.int32),
             np.concatenate(cols).astype(np.int32)),
            shape=sim.shape,
        )

    # ------------------------------------------------------------ pickling
    def __getstate__(self) -> dict:
        """Keep only what inference needs: the trimmed similarities and centred ratings.

        ``_raw_similarity``, ``_co_counts`` and ``_full_similarity`` exist for
        tuning and are dropped, as are the derived prediction matrices.
        """
        state = self.__dict__.copy()
        for key in ("_raw_similarity", "_co_counts", "_full_similarity",
                    "_ratings", "_ranking", "_centred", "_mask"):
            state[key] = None
        state["_sparse_centred"] = self._centred
        state["_sparse_mask"] = self._mask
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._centred = self._sparse_centred
        self._mask = self._sparse_mask

    def set_neighbours(self, k: int) -> "ItemCF":
        """Trim the item-item matrix to the k strongest neighbours per item."""
        assert self.similarity is not None
        self.n_neighbours = int(k)
        self.similarity = self._top_n_per_row(self._full_similarity, int(k))
        self._ratings = None
        self._ranking = None
        return self

    # ------------------------------------------------------------- matrices
    def rating_matrix(self) -> np.ndarray:
        if self._ratings is None:
            assert self.index is not None and self.means is not None
            numer = (self._centred @ self.similarity.T).toarray()
            denom = (self._mask @ abs(self.similarity).T).toarray()
            denom = np.where(denom > 0, denom, np.inf)
            pred = self.means[:, None] + numer / denom
            self._ratings = np.clip(pred, 0.5, 5.0).astype(np.float32)
        return self._ratings

    def ranking_matrix(self) -> np.ndarray:
        """Ranking score: the unnormalised item-item evidence for each candidate."""
        if self._ranking is None:
            assert self.index is not None
            self._ranking = (self._centred @ self.similarity.T).toarray().astype(np.float32)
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

    def similar_items(self, movie_id: int, k: int = 10) -> list[tuple[int, float]]:
        assert self.index is not None and self.similarity is not None
        i = self.index.movie_to_idx[int(movie_id)]
        row = self.similarity.getrow(i)
        pairs = sorted(zip(row.indices, row.data), key=lambda p: -abs(p[1]))[:k]
        return [(int(self.index.idx_to_movie[int(j)]), float(s)) for j, s in pairs]
