"""Evaluation: rating accuracy, Top-N ranking quality, and catalogue health.

Two families of metrics, because a recommender has two jobs:

* **Rating prediction** - how close is the predicted star value to the truth?
  RMSE and MAE on the held-out test block.
* **Top-N ranking** - is the shortlist any good? Precision@K, Recall@K,
  NDCG@K and Hit Rate@K, with "relevant" defined as a test rating >= 4.0.

Plus three catalogue-health measures that catch the failure mode ranking metrics
hide: a model that recommends the same 20 blockbusters to everybody can score
well and still be useless. Coverage, diversity and popularity bias expose that.

Test-set discipline: this module only ever *reads* the test block. Nothing it
returns is fed back into a hyper-parameter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .preprocessing import Index


# --------------------------------------------------------------------------
# Rating accuracy
# --------------------------------------------------------------------------
def rating_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty set of ratings.")
    err = y_pred - y_true
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "n": int(len(y_true)),
    }


def per_user_rmse(test: pd.DataFrame, predictions: np.ndarray) -> pd.Series:
    frame = test.copy()
    frame["pred"] = predictions
    return frame.groupby("userId").apply(
        lambda g: float(np.sqrt(np.mean((g["pred"] - g["rating"]) ** 2))), include_groups=False
    )


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------
def _dcg(relevances: np.ndarray) -> float:
    if len(relevances) == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, len(relevances) + 2))
    return float(np.sum(relevances * discounts))


def _relevant_by_user(test: pd.DataFrame, threshold: float) -> dict[int, list[int]]:
    frame = test[test["rating"] >= threshold]
    return {
        int(user_id): sorted(set(group["movieId"].astype(int)))
        for user_id, group in frame.groupby("userId")
    }


def full_catalog_ranking(
    score_matrix: np.ndarray,
    test: pd.DataFrame,
    index: Index,
    seen: dict[int, set[int]] | None = None,
    k: int = config.TOP_K,
    threshold: float = config.RELEVANCE_THRESHOLD,
) -> dict:
    """Rank every catalogue item the user has not interacted with.

    This is the harsh, realistic protocol: ~9,600 candidates per user and only
    three or four genuinely relevant ones. Absolute numbers are small by
    construction, which is exactly why it is reported alongside coverage.
    """
    if score_matrix.shape != (index.n_users, index.n_movies):
        raise ValueError("score_matrix shape does not match the index.")

    relevant = _relevant_by_user(test, threshold)
    precisions, recalls, ndcgs, hits = [], [], [], []
    recommended: list[list[int]] = []

    for user_id in index.user_ids:
        u = index.user_to_idx[int(user_id)]
        rel = set(relevant.get(int(user_id), []))
        if not rel:
            continue
        blocked = set(seen.get(int(user_id), set())) if seen else set()
        scores = score_matrix[u].astype(np.float64).copy()
        if blocked:
            blocked_idx = [index.movie_to_idx[m] for m in blocked if m in index.movie_to_idx]
            scores[blocked_idx] = -np.inf
        top_idx = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        top_movies = [int(index.idx_to_movie[int(i)]) for i in top_idx]

        found = rel.intersection(top_movies)
        precisions.append(len(found) / k)
        recalls.append(len(found) / len(rel))
        hits.append(1.0 if found else 0.0)
        gains = np.array([1.0 if m in rel else 0.0 for m in top_movies])
        ideal = np.ones(min(len(rel), k))
        ndcgs.append(_dcg(gains) / _dcg(ideal) if _dcg(ideal) > 0 else 0.0)
        recommended.append(top_movies)

    if not precisions:
        raise ValueError("No user had a relevant test item; cannot compute ranking metrics.")

    return {
        f"precision@{k}": float(np.mean(precisions)),
        f"recall@{k}": float(np.mean(recalls)),
        f"ndcg@{k}": float(np.mean(ndcgs)),
        f"hit_rate@{k}": float(np.mean(hits)),
        "n_users_evaluated": int(len(precisions)),
        "_recommended": recommended,
    }


def sampled_ranking(
    score_matrix: np.ndarray,
    test: pd.DataFrame,
    index: Index,
    seen: dict[int, set[int]] | None = None,
    k: int = config.TOP_K,
    threshold: float = config.RELEVANCE_THRESHOLD,
    n_negatives: int = 99,
    reps: int = 5,
    seed: int = config.RANDOM_STATE,
) -> dict:
    """One relevant item against 99 sampled unseen items (the NCF-style protocol).

    Full-catalogue ranking is dominated by how popular a film is, because the
    user's future ratings really are popularity-driven. This protocol asks a
    cleaner question: given one film they did rate highly and 99 they did not,
    does the model rank the good one in the top k? A random ranker scores 10/100
    on Hit Rate, so 0.10 is the floor by construction.
    """
    if score_matrix.shape != (index.n_users, index.n_movies):
        raise ValueError("score_matrix shape does not match the index.")

    rng = np.random.default_rng(seed)
    relevant = _relevant_by_user(test, threshold)
    hits, ndcgs, precisions, recalls = [], [], [], []

    for user_id in index.user_ids:
        positives = relevant.get(int(user_id), [])
        if not positives:
            continue
        u = index.user_to_idx[int(user_id)]
        blocked = set(seen.get(int(user_id), set())) if seen else set()
        blocked_idx = {index.movie_to_idx[m] for m in blocked if m in index.movie_to_idx}
        allowed = np.array(
            [i for i in range(index.n_movies) if i not in blocked_idx], dtype=np.int64
        )
        if len(allowed) <= n_negatives:
            n_negatives = max(1, len(allowed) - 1)

        chosen = rng.choice(
            positives, size=min(reps, len(positives)), replace=False
        )
        for movie_id in chosen:
            pos_idx = index.movie_to_idx[int(movie_id)]
            pool = allowed[allowed != pos_idx]
            negatives = rng.choice(pool, size=n_negatives, replace=False)
            candidates = np.concatenate([[pos_idx], negatives])
            rng.shuffle(candidates)

            scores = score_matrix[u, candidates].astype(np.float64)
            # Deterministic tie-break so an all-equal score vector (the global-mean
            # baseline) cannot win by candidate ordering.
            scores = scores + rng.random(len(scores)) * 1e-9
            order = np.argsort(-scores)[:k]
            top = candidates[order]

            hit = 1.0 if pos_idx in set(int(t) for t in top) else 0.0
            hits.append(hit)
            precisions.append(hit / k)
            recalls.append(hit)  # exactly one relevant item per query
            gains = np.array([1.0 if int(t) == pos_idx else 0.0 for t in top])
            ndcgs.append(_dcg(gains))  # ideal DCG with one relevant item is 1.0

    if not hits:
        raise ValueError("No user had a relevant test item; cannot compute ranking metrics.")

    return {
        f"precision@{k}": float(np.mean(precisions)),
        f"recall@{k}": float(np.mean(recalls)),
        f"ndcg@{k}": float(np.mean(ndcgs)),
        f"hit_rate@{k}": float(np.mean(hits)),
        "n_queries": int(len(hits)),
    }


def ranking_metrics(*args, **kwargs) -> dict:
    """Backwards-compatible alias for the full-catalogue protocol."""
    return full_catalog_ranking(*args, **kwargs)


# --------------------------------------------------------------------------
# Catalogue health
# --------------------------------------------------------------------------
def catalogue_coverage(recommended: list[list[int]], index: Index) -> float:
    """Share of the catalogue that appears in at least one user's shortlist."""
    unique = {m for row in recommended for m in row}
    return float(len(unique) / index.n_movies)


def intra_list_diversity(recommended: list[list[int]], genre_matrix: np.ndarray, index: Index) -> float:
    """1 - mean pairwise cosine between genre vectors inside each shortlist.

    0 would mean every list is the same genre repeated; 1 means no genre overlap.
    """
    if not recommended:
        return 0.0
    scores = []
    for row in recommended:
        if len(row) < 2:
            continue
        idx = [index.movie_to_idx[m] for m in row]
        vecs = genre_matrix[idx].astype(np.float64)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        unit = vecs / norms
        sim = unit @ unit.T
        n = len(idx)
        off_diag = (sim.sum() - np.trace(sim)) / (n * (n - 1))
        scores.append(1.0 - float(off_diag))
    return float(np.mean(scores)) if scores else 0.0


def popularity_bias(
    recommended: list[list[int]], train: pd.DataFrame, index: Index
) -> dict[str, float]:
    """How mainstream are the recommendations?

    ``mean_popularity_percentile`` is the average popularity rank (0 = most
    popular film in the catalogue, 1 = least). A model that only ever shows
    blockbusters sits near 0. ``mean_log_ratings`` reports the same idea on a
    log scale, and ``share_from_top_1pct`` says how much of the output comes from
    the 1% most-rated films.
    """
    counts = train.groupby("movieId").size().reindex(index.movie_ids).fillna(0).to_numpy(dtype=float)
    order = np.argsort(-counts)
    percentile = np.empty_like(counts)
    percentile[order] = np.arange(len(counts)) / max(len(counts) - 1, 1)
    log_counts = np.log1p(counts)
    top_1pct = max(1, int(round(0.01 * len(counts))))
    top_set = set(order[:top_1pct].tolist())

    flat = [(index.movie_to_idx[m]) for row in recommended for m in row]
    if not flat:
        return {"mean_popularity_percentile": 0.0, "mean_log_ratings": 0.0, "share_from_top_1pct": 0.0}
    return {
        "mean_popularity_percentile": float(np.mean(percentile[flat])),
        "mean_log_ratings": float(np.mean(log_counts[flat])),
        "share_from_top_1pct": float(np.mean([1.0 if i in top_set else 0.0 for i in flat])),
    }


def novelty(recommended: list[list[int]], train: pd.DataFrame, index: Index) -> float:
    """Mean self-information of a recommendation: -log2(p(item)). Higher = less obvious."""
    counts = train.groupby("movieId").size().reindex(index.movie_ids).fillna(0).to_numpy(dtype=float)
    probs = counts / max(counts.sum(), 1)
    flat = [index.movie_to_idx[m] for row in recommended for m in row]
    if not flat:
        return 0.0
    values = [(-np.log2(probs[i]) if probs[i] > 0 else np.log2(max(counts.sum(), 1))) for i in flat]
    return float(np.mean(values))


# --------------------------------------------------------------------------
# Full model scorecard
# --------------------------------------------------------------------------
def evaluate_model(
    model,
    test: pd.DataFrame,
    index: Index,
    genre_matrix: np.ndarray,
    train: pd.DataFrame,
    seen: dict[int, set[int]] | None = None,
    k: int = config.TOP_K,
) -> dict:
    """Run every metric for one fitted model and return a flat dict.

    ``rmse``/``mae`` come from the rating-prediction matrix. The four Top-N
    metrics are reported under two protocols (see ``full_catalog_ranking`` and
    ``sampled_ranking``). Catalogue health is measured on the full-catalogue
    shortlists, because that is the shelf a user would actually see.
    """
    ratings = model.rating_matrix()
    rows = test["userId"].map(index.user_to_idx).to_numpy()
    cols = test["movieId"].map(index.movie_to_idx).to_numpy()
    preds = ratings[rows, cols]
    rating_part = rating_metrics(test["rating"].to_numpy(), preds)

    score_matrix = model.ranking_matrix()
    full = full_catalog_ranking(score_matrix, test, index, seen=seen, k=k)
    recommended = full.pop("_recommended")
    sampled = sampled_ranking(score_matrix, test, index, seen=seen, k=k)

    return {
        "model": model.name,
        "kind": model.kind,
        **rating_part,
        **{f"full_{name}": value for name, value in full.items()},
        **{f"sampled_{name}": value for name, value in sampled.items()},
        "catalogue_coverage": catalogue_coverage(recommended, index),
        "intra_list_diversity": intra_list_diversity(recommended, genre_matrix, index),
        **popularity_bias(recommended, train, index),
        "novelty": novelty(recommended, train, index),
        "_recommended": recommended,
    }
