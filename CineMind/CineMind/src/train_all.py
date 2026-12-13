"""The whole CineMind pipeline, from CSV to saved models and metrics.

Run it with::

    python -m src.train_all

It writes ``artifacts/`` (models, matrices, cleaned tables), ``reports/metrics/``
(JSON results) and ``reports/figures/`` (every chart used in the report).

Order of operations is the leakage contract:
    clean -> split (train/val/test) -> fit on train -> tune on val -> score test once
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config, evaluation
from .data_loading import load_raw
from .features import (
    build_content_matrix,
    build_genre_space,
    item_feature_frame,
    reduce_user_features,
    scale_user_features,
    user_feature_frame,
    user_genre_mix,
    user_genre_profile,
)
from .models import (
    AudienceMiner,
    GenreContentFilter,
    GlobalMeanBaseline,
    ItemCF,
    PopularityBaseline,
    UserCF,
)
from .preprocessing import (
    build_index,
    centre_by_user,
    clean_all,
    sparsity,
    temporal_split,
    to_matrix,
    user_means,
)


@dataclass
class PipelineResult:
    metrics: dict
    tuning: dict
    split_report: dict
    cleaning_report: dict


def _log(message: str) -> None:
    print(f"[CineMind] {message}", flush=True)


def prepare() -> dict:
    """Load, clean, split, and build every feature. Returns a context dict."""
    _log("loading raw data")
    raw = load_raw()
    cleaned = clean_all(raw)
    _log(f"cleaned: {cleaned.report}")

    split = temporal_split(cleaned.ratings)
    _log(f"split: {split.report()}")

    index = build_index(cleaned.movies, cleaned.ratings)
    means = user_means(split.train, index)
    r_train = to_matrix(split.train, index)
    r_centred = centre_by_user(r_train, means)

    genre_space = build_genre_space(cleaned.movies, index)
    profile = user_genre_profile(split.train, index, genre_space, means)
    user_frame = user_feature_frame(
        split.train, cleaned.movies, index, genre_space, profile, means
    )
    global_mean = float(split.train["rating"].mean())
    item_frame, bayes_m = item_feature_frame(split.train, cleaned.movies, index, global_mean)
    mix_frame = user_genre_mix(split.train, index, genre_space)
    tfidf_matrix, tfidf_vectoriser, safe_tag_count = build_content_matrix(
        cleaned.movies, cleaned.tags, split.train, index
    )

    pref_columns = [c for c in user_frame.columns if c.startswith("pref_")]
    scaled, scaler, scaled_columns = scale_user_features(user_frame[pref_columns])
    svd_values, svd = reduce_user_features(scaled, n_components=min(10, len(pref_columns) - 1))

    return {
        "raw": raw,
        "cleaned": cleaned,
        "split": split,
        "index": index,
        "means": means,
        "r_train": r_train,
        "r_centred": r_centred,
        "genre_space": genre_space,
        "profile": profile,
        "user_frame": user_frame,
        "item_frame": item_frame,
        "global_mean": global_mean,
        "bayes_m": bayes_m,
        "tfidf_matrix": tfidf_matrix,
        "tfidf_vectoriser": tfidf_vectoriser,
        "safe_tag_count": safe_tag_count,
        "scaled": scaled,
        "scaler": scaler,
        "scaled_columns": scaled_columns,
        "svd_values": svd_values,
        "svd": svd,
        "pref_columns": pref_columns,
        "mix_frame": mix_frame,
    }


def tune(ctx: dict) -> tuple[dict, dict]:
    """Hyper-parameter search on the validation block only.

    Returns (best_params, full_tuning_table). The test block is never read here.
    """
    index, split = ctx["index"], ctx["split"]
    seen = {int(u): set(g["movieId"].astype(int)) for u, g in split.train.groupby("userId")}
    val = split.val
    table: dict[str, list[dict]] = {}
    genre_dense = ctx["genre_space"].matrix.toarray()

    def quick(model) -> dict:
        """Validation score for one candidate: RMSE plus a cheap Top-N probe."""
        ratings = model.rating_matrix()
        rows = val["userId"].map(index.user_to_idx).to_numpy()
        cols = val["movieId"].map(index.movie_to_idx).to_numpy()
        rmse = evaluation.rating_metrics(val["rating"].to_numpy(), ratings[rows, cols])["rmse"]
        topn = evaluation.sampled_ranking(
            model.ranking_matrix(), val, index, seen=seen, k=10, reps=2
        )
        return {"rmse": float(rmse), "sampled_ndcg@10": topn["ndcg@10"],
                "sampled_hit_rate@10": topn["hit_rate@10"]}

    # ---- user-based CF: neighbourhood size
    _log("tuning user-based CF")
    user_cf = UserCF(n_neighbours=config.USER_CF_NEIGHBOURS).fit(split.train, index, ctx["means"])
    rows = []
    for k in (10, 20, 40, 60, 80):
        user_cf.set_neighbours(k)
        rows.append({"n_neighbours": k, **quick(user_cf)})
    table["user_cf"] = rows
    best_user_k = max(rows, key=lambda r: r["sampled_ndcg@10"])["n_neighbours"]

    # ---- item-based CF: significance weighting, then neighbourhood size
    _log("tuning item-based CF")
    item_cf = ItemCF(n_neighbours=config.ITEM_CF_NEIGHBOURS).fit(split.train, index, ctx["means"])
    shrink_rows = []
    for lam in (10, 25, 50, 100, 200):
        item_cf.set_shrinkage(lam)
        shrink_rows.append({"shrinkage": lam, **quick(item_cf)})
    table["item_cf_shrinkage"] = shrink_rows
    best_shrinkage = max(shrink_rows, key=lambda r: r["sampled_ndcg@10"])["shrinkage"]
    item_cf.set_shrinkage(best_shrinkage)

    rows = []
    for k in (40, 60, 80, 100):
        item_cf.set_neighbours(k)
        rows.append({"n_neighbours": k, **quick(item_cf)})
    table["item_cf"] = rows
    best_item_k = max(rows, key=lambda r: r["sampled_ndcg@10"])["n_neighbours"]

    # ---- content filter: genre-signal scale
    _log("tuning content filter")
    content = GenreContentFilter().fit(
        split.train, index, ctx["means"], ctx["profile"], ctx["genre_space"], ctx["item_frame"]
    )
    rows = []
    for alpha in (0.5, 1.0, 1.5, 2.0):
        content.alpha = alpha
        content._ratings = None
        rows.append({"alpha": alpha, **quick(content)})
    best_alpha = min(rows, key=lambda r: r["rmse"])["alpha"]
    content.alpha = best_alpha
    content._ratings = None
    prior_rows = []
    for weight in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        content.prior_weight = weight
        prior_rows.append({"prior_weight": weight, **quick(content)})
    table["content_prior"] = prior_rows
    best_prior = max(prior_rows, key=lambda r: r["sampled_ndcg@10"])["prior_weight"]
    content.prior_weight = best_prior
    table["content"] = rows

    # ---- K-Means: number of clusters (silhouette on training users)
    _log("tuning K-Means")
    profile_frame = ctx["mix_frame"]
    miner = AudienceMiner().fit(profile_frame, k_range=range(3, 11))
    rows = [
        {"k": k, "inertia": i, "silhouette": s}
        for k, i, s in zip(miner.diagnostics.k_values, miner.diagnostics.inertia, miner.diagnostics.silhouette)
    ]
    table["kmeans"] = rows
    best_k = miner.diagnostics.best_k()

    best = {
        "user_cf_n_neighbours": int(best_user_k),
        "item_cf_n_neighbours": int(best_item_k),
        "item_cf_shrinkage": float(best_shrinkage),
        "content_alpha": float(best_alpha),
        "content_prior_weight": float(best_prior),
        "kmeans_k": int(best_k),
    }
    return best, table


def fit_final(ctx: dict, best: dict) -> dict:
    """Fit every model with the chosen hyper-parameters on the training block."""
    index, split = ctx["index"], ctx["split"]
    genre_dense = ctx["genre_space"].matrix.toarray()

    _log("fitting final models")
    baseline_mean = GlobalMeanBaseline().fit(split.train, index)
    baseline_pop = PopularityBaseline().fit(split.train, index, ctx["item_frame"])

    user_cf = UserCF(n_neighbours=best["user_cf_n_neighbours"]).fit(split.train, index, ctx["means"])
    item_cf = ItemCF(
        n_neighbours=best["item_cf_n_neighbours"], shrinkage=best["item_cf_shrinkage"]
    ).fit(split.train, index, ctx["means"])
    content = GenreContentFilter(
        alpha=best["content_alpha"], prior_weight=best["content_prior_weight"]
    ).fit(
        split.train, index, ctx["means"], ctx["profile"], ctx["genre_space"], ctx["item_frame"]
    )

    profile_frame = ctx["mix_frame"]
    miner = AudienceMiner().fit(profile_frame, k_range=range(3, 11), n_clusters=best["kmeans_k"])
    cluster_labels = pd.Series(miner.labels, index=index.user_ids, name="cluster")

    return {
        "baseline_mean": baseline_mean,
        "baseline_popularity": baseline_pop,
        "user_cf": user_cf,
        "item_cf": item_cf,
        "content": content,
        "audience": miner,
        "cluster_labels": cluster_labels,
        "genre_dense": genre_dense,
    }


def evaluate_all(ctx: dict, models: dict) -> dict:
    """Score every model on validation (for the record) and test (final numbers)."""
    index, split = ctx["index"], ctx["split"]
    genre_dense = models["genre_dense"]
    seen = {int(u): set(g["movieId"].astype(int)) for u, g in split.train.groupby("userId")}

    results = {}
    for key in ("baseline_mean", "baseline_popularity", "user_cf", "item_cf", "content"):
        model = models[key]
        val = evaluation.evaluate_model(model, split.val, index, genre_dense, split.train, seen)
        val.pop("_recommended", None)
        test = evaluation.evaluate_model(model, split.test, index, genre_dense, split.train, seen)
        test.pop("_recommended", None)
        results[key] = {"validation": val, "test": test}
        _log(
            f"{model.name}: test RMSE {test['rmse']:.4f} | "
            f"sampled NDCG@10 {test['sampled_ndcg@10']:.4f} | "
            f"full NDCG@10 {test['full_ndcg@10']:.4f}"
        )

    # Paired significance test on per-user RMSE (user-CF vs item-CF vs baseline).
    from scipy import stats

    per_user = {}
    for key in ("baseline_mean", "user_cf", "item_cf", "content"):
        preds = models[key].rating_matrix()
        rows = split.test["userId"].map(index.user_to_idx).to_numpy()
        cols = split.test["movieId"].map(index.movie_to_idx).to_numpy()
        frame = split.test.copy()
        frame["pred"] = preds[rows, cols]
        per_user[key] = frame.groupby("userId").apply(
            lambda g: float(np.sqrt(np.mean((g["pred"] - g["rating"]) ** 2))), include_groups=False
        )

    comparisons = {}
    for a, b in (("user_cf", "baseline_mean"), ("item_cf", "baseline_mean"),
                 ("item_cf", "user_cf"), ("content", "baseline_mean")):
        stat, p = stats.ttest_rel(per_user[a], per_user[b])
        comparisons[f"{a}_vs_{b}"] = {
            "mean_rmse_a": float(per_user[a].mean()),
            "mean_rmse_b": float(per_user[b].mean()),
            "t_statistic": float(stat),
            "p_value": float(p),
            "significant_at_0.05": bool(p < 0.05),
        }

    return {"models": results, "significance": comparisons}


def save(ctx: dict, models: dict, best: dict, metrics: dict, tuning: dict) -> None:
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    config.METRIC_DIR.mkdir(parents=True, exist_ok=True)
    split, index = ctx["split"], ctx["index"]

    split.train.to_csv(config.TRAIN_DF, index=False)
    split.val.to_csv(config.VAL_DF, index=False)
    split.test.to_csv(config.TEST_DF, index=False)
    ctx["cleaned"].movies.to_csv(config.MOVIES_CLEAN, index=False)
    ctx["genre_space"].as_frame().to_csv(config.ITEM_GENRES)
    ctx["item_frame"].to_csv(config.ITEM_FEATURES)
    ctx["user_frame"].to_csv(config.USER_FEATURES)
    np.save(config.X_USER_SCALED, ctx["scaled"])
    np.save(config.X_USER_SVD, ctx["svd_values"])
    from scipy.sparse import save_npz
    save_npz(config.R_TRAIN, ctx["r_train"])
    save_npz(config.R_TRAIN_CENTERED, ctx["r_centred"])
    save_npz(config.ITEM_TFIDF, ctx["tfidf_matrix"])

    prep_bundle = {
        "user_to_idx": index.user_to_idx,
        "idx_to_user": index.idx_to_user,
        "movie_to_idx": index.movie_to_idx,
        "idx_to_movie": index.idx_to_movie,
        "user_ids": index.user_ids,
        "movie_ids": index.movie_ids,
        "user_means": ctx["means"],
        "global_mean": ctx["global_mean"],
        "bayesian_m": ctx["bayes_m"],
        "genre_columns": ctx["genre_space"].columns,
        "genre_encoder": ctx["genre_space"].encoder,
        "pref_columns": ctx["pref_columns"],
        "scaler": ctx["scaler"],
        "scaled_columns": ctx["scaled_columns"],
        "svd": ctx["svd"],
        "tfidf": ctx["tfidf_vectoriser"],
        "best_params": best,
        "split_report": split.report(),
        "cleaning_report": ctx["cleaned"].report,
    }
    joblib.dump(prep_bundle, config.PREP_BUNDLE, compress=3)

    model_bundle = {
        "baseline_mean": models["baseline_mean"],
        "baseline_popularity": models["baseline_popularity"],
        "user_cf": models["user_cf"],
        "item_cf": models["item_cf"],
        "content": models["content"],
        "audience": models["audience"],
        "cluster_labels": models["cluster_labels"],
        "item_frame": ctx["item_frame"],
        "user_frame": ctx["user_frame"],
        "genre_matrix": ctx["genre_space"].matrix,
        "profile": ctx["profile"],
        "means": ctx["means"],
        "movie_ids": index.movie_ids,
        "user_ids": index.user_ids,
        "global_mean": ctx["global_mean"],
        "best_params": best,
        "metrics": metrics,
    }
    joblib.dump(model_bundle, config.MODEL_BUNDLE, compress=3)
    _log(f"saved models to {config.MODEL_BUNDLE}")

    with open(config.METRICS_JSON, "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open(config.TUNING_JSON, "w") as fh:
        json.dump({"best": best, "grid": tuning}, fh, indent=2)


def run() -> PipelineResult:
    started = time.time()
    ctx = prepare()
    best, tuning = tune(ctx)
    models = fit_final(ctx, best)
    metrics = evaluate_all(ctx, models)
    metrics["dataset"] = {
        "n_ratings": int(len(ctx["cleaned"].ratings)),
        "n_users": int(ctx["index"].n_users),
        "n_movies": int(ctx["index"].n_movies),
        "n_rated_movies": int(ctx["cleaned"].ratings["movieId"].nunique()),
        "sparsity": float(sparsity(ctx["r_train"])),
        "global_train_mean": ctx["global_mean"],
        "bayesian_m": ctx["bayes_m"],
        "tfidf_features": int(ctx["tfidf_matrix"].shape[1]),
        "training_safe_tags": ctx["safe_tag_count"],
        "user_features": int(ctx["user_frame"].shape[1]),
    }
    metrics["split"] = ctx["split"].report()
    metrics["cleaning"] = ctx["cleaned"].report
    metrics["clustering"] = {
        "k": int(models["audience"].n_clusters),
        "diagnostics": models["audience"].diagnostics.as_frame().to_dict(orient="list"),
        "profiles": models["audience"].cluster_profiles.to_dict(orient="records"),
    }
    save(ctx, models, best, metrics, tuning)
    _log(f"done in {time.time() - started:.1f}s")
    return PipelineResult(metrics, tuning, ctx["split"].report(), ctx["cleaned"].report)


if __name__ == "__main__":
    run()
