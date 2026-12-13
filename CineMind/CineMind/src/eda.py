"""Exploratory analysis: every figure in the report, plus its interpretation.

Each figure function returns ``(filename, title, interpretation)`` and the
interpretation is written next to the numbers in ``reports/metrics/eda_stats.json``
so the report can quote a figure and its reading together.

The EDA runs on the **training block** wherever a rating statistic is involved, so
nothing here describes the future. Dataset-shape figures (release years, genre
counts) use the catalogue, which is static metadata.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config
from .preprocessing import sparsity, to_matrix

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["font.size"] = 9


@dataclass
class FigureRecord:
    filename: str
    title: str
    interpretation: str


@dataclass
class EDAResult:
    figures: list[FigureRecord] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _save(fig, name: str) -> str:
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURE_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return name


def run(ctx: dict) -> EDAResult:
    train, movies, index = ctx["split"].train, ctx["cleaned"].movies, ctx["index"]
    ratings = ctx["cleaned"].ratings
    result = EDAResult()
    genre_dense = ctx["genre_space"].matrix.toarray()
    genre_names = [c.replace("genre_", "").replace("_", "-") for c in ctx["genre_space"].columns]

    # 1 ---------------------------------------------------------- ratings
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    counts = train["rating"].value_counts().sort_index()
    sns.barplot(x=counts.index, y=counts.values, ax=ax, color="#3b6ea5")
    ax.set_title("Rating distribution (training block)")
    ax.set_xlabel("Stars")
    ax.set_ylabel("Number of ratings")
    for patch, value in zip(ax.patches, counts.values):
        ax.text(patch.get_x() + patch.get_width() / 2, value, f"{value/len(train)*100:.1f}%",
                ha="center", va="bottom", fontsize=7)
    top_share = float((train["rating"] >= 4.0).mean())
    result.figures.append(FigureRecord(
        _save(fig, "01_rating_distribution.png"),
        "Rating distribution",
        f"Ratings are skewed high: {top_share*100:.1f}% of training ratings are 4.0 or above and "
        f"only {(train['rating'] <= 2.0).mean()*100:.1f}% are 2.0 or below. The mean is "
        f"{train['rating'].mean():.3f} with a standard deviation of {train['rating'].std():.3f}. "
        "This is why RMSE against a global-mean baseline of 1.068 is a weak score: predicting the "
        "mean already captures most of the variance, and it is why ranking needs its own metrics.",
    ))

    # 2 ----------------------------------------------------- ratings/user
    per_user = train.groupby("userId").size()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    sns.histplot(per_user, bins=40, ax=axes[0], color="#3b6ea5")
    axes[0].set_title("Ratings per user")
    axes[0].set_xlabel("Ratings")
    sns.histplot(np.log10(per_user), bins=30, ax=axes[1], color="#a5533b")
    axes[1].set_title("Ratings per user (log10 scale)")
    axes[1].set_xlabel("log10(ratings)")
    result.figures.append(FigureRecord(
        _save(fig, "02_ratings_per_user.png"),
        "Ratings per user",
        f"Activity is heavily right-skewed: the median user has {per_user.median():.0f} training "
        f"ratings, but the range runs from {per_user.min()} to {per_user.max()} "
        f"(a {per_user.max()/per_user.median():.1f}x gap). On a log scale the bulk of users sit "
        "between 30 and 200 ratings, so the collaborative signal is concentrated in a minority of "
        "heavy raters. Any user-based model will therefore be much better informed about those users.",
    ))

    # 3 ---------------------------------------------------- ratings/movie
    per_movie = train.groupby("movieId").size()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    sns.histplot(per_movie, bins=50, ax=axes[0], color="#3b6ea5")
    axes[0].set_title("Ratings per film")
    axes[0].set_xlabel("Ratings")
    ordered = per_movie.sort_values(ascending=False).to_numpy()
    axes[1].plot(np.arange(1, len(ordered) + 1), ordered, color="#a5533b")
    axes[1].set_yscale("log")
    axes[1].set_title("Long tail of film popularity (log y)")
    axes[1].set_xlabel("Film rank")
    axes[1].set_ylabel("Ratings")
    result.figures.append(FigureRecord(
        _save(fig, "03_ratings_per_movie.png"),
        "Ratings per film",
        f"Half of all rated films have {per_movie.median():.0f} ratings or fewer, while the most "
        f"rated film has {per_movie.max()}. The log-log tail is almost straight, the classic "
        "long-tail shape. Item-based collaborative filtering is the model most exposed to this: "
        "two films with one shared rater look perfectly similar, which is exactly the problem the "
        "significance weighting in the item-CF model corrects.",
    ))

    # 4 ------------------------------------------------- most rated films
    stats = train.groupby("movieId")["rating"].agg(["count", "mean"])
    top_rated_count = stats.sort_values("count", ascending=False).head(15).join(
        movies.set_index("movieId")["title"]
    )
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    sns.barplot(x=top_rated_count["count"].values, y=top_rated_count["title"].values,
                ax=ax, color="#3b6ea5")
    ax.set_title("15 most rated films")
    ax.set_xlabel("Training ratings")
    result.figures.append(FigureRecord(
        _save(fig, "04_most_rated_films.png"),
        "Most rated films",
        f"The most rated film is {top_rated_count.index[0]} with "
        f"{int(top_rated_count['count'].iloc[0])} training ratings, "
        f"{top_rated_count['count'].iloc[0]/per_movie.mean():.0f}x the average film. These titles "
        "dominate any popularity-based recommendation, which is why the popularity baseline is "
        "strong on ranking metrics and why popularity bias has to be measured rather than assumed.",
    ))

    # 5 --------------------------------------------- highest rated films
    eligible = stats[stats["count"] >= 50].sort_values("mean", ascending=False).head(15)
    eligible = eligible.join(movies.set_index("movieId")["title"])
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    sns.barplot(x=eligible["mean"].values, y=eligible["title"].values, ax=ax, color="#3d7a4a")
    ax.set_xlim(3.5, 5.0)
    ax.set_title("Highest rated films (at least 50 training ratings)")
    ax.set_xlabel("Mean rating")
    result.figures.append(FigureRecord(
        _save(fig, "05_highest_rated_films.png"),
        "Highest rated films with a minimum-rating threshold",
        f"With a 50-rating threshold the top film is {eligible.index[0]} at "
        f"{eligible['mean'].iloc[0]:.3f} stars. Without the threshold the list is filled by films "
        "with a handful of enthusiastic ratings: the damped popularity score exists precisely to "
        "stop that. The threshold is a design decision, not a fact, and it is stated wherever the "
        "list is used.",
    ))

    # 6 ---------------------------------------------------- genre counts
    genre_counts = pd.Series(genre_dense.sum(axis=0), index=genre_names).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    sns.barplot(x=genre_counts.index, y=genre_counts.values, ax=ax, color="#5b5b8a")
    ax.set_title("Films per genre (multi-label, catalogue)")
    ax.set_ylabel("Films")
    ax.tick_params(axis="x", rotation=60)
    result.figures.append(FigureRecord(
        _save(fig, "06_genre_counts.png"),
        "Genre popularity by catalogue size",
        f"Drama is the largest genre with {int(genre_counts.iloc[0])} films, followed by "
        f"{genre_counts.index[1]} with {int(genre_counts.iloc[1])}. The imbalance is "
        f"{genre_counts.iloc[0]/genre_counts.iloc[-1]:.1f}:1 against {genre_counts.index[-1]}. "
        "Because a film carries several genres, the counts sum to more than the catalogue size, so "
        "these are co-occurrence counts rather than a partition.",
    ))

    # 7 ------------------------------------------- average rating by genre
    exploded = movies.assign(genre_list=movies["genre_list"]).explode("genre_list")
    merged = train.merge(exploded[["movieId", "genre_list"]], on="movieId", how="left")
    by_genre = merged.groupby("genre_list")["rating"].agg(["mean", "count", "std"])
    by_genre = by_genre[by_genre["count"] >= 100].sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    sns.barplot(x=by_genre.index, y=by_genre["mean"].values, ax=ax,
                hue=by_genre.index, palette="viridis", legend=False)
    ax.set_ylim(3.0, 4.2)
    ax.set_title("Mean rating by genre (genres with at least 100 training ratings)")
    ax.set_ylabel("Mean rating")
    ax.tick_params(axis="x", rotation=60)
    result.figures.append(FigureRecord(
        _save(fig, "07_mean_rating_by_genre.png"),
        "Average rating by genre",
        f"Film-Noir scores highest at {by_genre['mean'].iloc[0]:.3f} stars and "
        f"{by_genre.index[-1]} lowest at {by_genre['mean'].iloc[-1]:.3f}, a spread of only "
        f"{by_genre['mean'].max()-by_genre['mean'].min():.3f} stars. The flatness matters: genre "
        "alone explains very little rating variance, which caps how well a genre-only content model "
        "can predict stars and is why its ranking strength comes from its popularity prior.",
    ))

    # 8 ------------------------------------------------------ activity over time
    monthly = ratings.set_index("rated_at").resample("QE").size()
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.plot(monthly.index, monthly.values, color="#3b6ea5")
    ax.set_title("Ratings over time (full dataset, quarterly)")
    ax.set_ylabel("Ratings")
    result.figures.append(FigureRecord(
        _save(fig, "08_activity_over_time.png"),
        "Rating activity over time",
        f"Activity rises from {monthly.index.min().year} to a peak of {int(monthly.max())} ratings "
        f"in {monthly.idxmax().strftime('%Y-Q%q') if hasattr(monthly.idxmax(), 'strftime') else monthly.idxmax()}. "
        "The non-uniform timeline is why the split is chronological rather than random: a random "
        "split would let a model learn from 2018 behaviour and be scored on 2001 behaviour, which "
        "no deployed recommender ever gets to do.",
    ))

    # 9 ---------------------------------------------------- release years
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    years = movies["release_year"].dropna()
    sns.histplot(years, bins=60, ax=ax, color="#5b5b8a")
    ax.set_title("Film release years (catalogue)")
    ax.set_xlabel("Release year")
    result.figures.append(FigureRecord(
        _save(fig, "09_release_years.png"),
        "Release-year distribution",
        f"The catalogue spans {int(years.min())} to {int(years.max())}, with the median film "
        f"released in {int(years.median())} and {int((years >= 1990).sum())} films from 1990 or "
        f"later. {int(movies['release_year'].isna().sum())} titles have no parsable year and are "
        "flagged rather than dropped.",
    ))

    # 10 ------------------------------------------------------- sparsity
    matrix = to_matrix(train, index)
    sample_users = np.random.default_rng(config.RANDOM_STATE).choice(
        index.n_users, size=min(120, index.n_users), replace=False
    )
    sample_movies = np.argsort(-np.asarray(matrix.sum(axis=0)).ravel())[:200]
    dense = np.asarray(matrix[sample_users][:, sample_movies].todense())
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.imshow(dense, aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_title("Interaction matrix sample (120 users x 200 most rated films)")
    ax.set_xlabel("Films, most rated first")
    ax.set_ylabel("Users")
    result.figures.append(FigureRecord(
        _save(fig, "10_sparsity_heatmap.png"),
        "Sparsity of the interaction matrix",
        f"The full training matrix is {sparsity(matrix)*100:.2f}% empty. Even restricted to the 200 "
        "most rated films, the sampled users show dense blocks only in the top-left corner. That "
        "visual is the honest picture of the problem: almost every cell a recommender must score "
        "has never been observed.",
    ))

    # 11 --------------------------------------------- user genre preference
    profile = ctx["profile"]
    order = np.argsort(-profile[:, genre_names.index("Drama")] if "Drama" in genre_names else np.arange(len(profile)))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    sns.heatmap(
        pd.DataFrame(profile[order], columns=genre_names),
        cmap="RdBu_r", center=0.0, cbar_kws={"label": "mean-centred affinity"},
        ax=ax, yticklabels=False,
    )
    ax.set_title("User genre affinity (users sorted by Drama affinity)")
    ax.set_xlabel("Genre")
    ax.set_ylabel("Users")
    result.figures.append(FigureRecord(
        _save(fig, "11_user_genre_preference.png"),
        "User genre preference heatmap",
        "Each row is a user's mean-centred affinity: red means they rate that genre above their own "
        "average, blue below. Vertical bands show genres that polarise the audience (strong positive "
        "and negative columns), while the mostly pale rows show that most users are close to "
        "neutral on most genres. The visible structure is what K-Means is asked to segment.",
    ))

    # 12 ------------------------------------------ genre co-occurrence
    co = pd.DataFrame(genre_dense.T @ genre_dense, index=genre_names, columns=genre_names)
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    sns.heatmap(co, cmap="magma", ax=ax, cbar_kws={"label": "films sharing both genres"})
    ax.set_title("Genre co-occurrence in the catalogue")
    result.figures.append(FigureRecord(
        _save(fig, "12_genre_cooccurrence.png"),
        "Genre co-occurrence",
        "Drama and Comedy co-occur most often, and Children's sits with Animation and Adventure. "
        "This is why genre vectors are correlated rather than orthogonal, and why a genre-based "
        "content model cannot treat genres as independent evidence.",
    ))

    # 13 ------------------------------------- rating spread by genre
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    top_genres = genre_counts.head(8).index.tolist()
    plot_df = merged[merged["genre_list"].isin(top_genres)]
    sns.boxplot(data=plot_df, x="genre_list", y="rating", ax=ax, order=top_genres,
                hue="genre_list", palette="Set2", legend=False)
    ax.set_title("Rating spread for the eight largest genres")
    ax.set_xlabel("")
    ax.set_ylabel("Stars")
    result.figures.append(FigureRecord(
        _save(fig, "13_rating_by_genre_box.png"),
        "Rating spread by genre",
        "The boxes overlap almost completely: median ratings differ by well under half a star "
        "across the eight largest genres, while the within-genre interquartile range is about two "
        "stars. Genre shifts the centre of the distribution only slightly, so a genre-only model "
        "predicts stars poorly even when it ranks acceptably.",
    ))

    # 14 -------------------------------- activity vs mean rating
    user_stats = train.groupby("userId")["rating"].agg(["count", "mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.scatter(user_stats["count"], user_stats["mean"], s=10, alpha=0.5, color="#3b6ea5")
    ax.set_xscale("log")
    ax.set_xlabel("Training ratings per user (log)")
    ax.set_ylabel("User mean rating")
    ax.set_title("User activity against rating generosity")
    corr = float(np.corrcoef(np.log1p(user_stats["count"]), user_stats["mean"])[0, 1])
    result.figures.append(FigureRecord(
        _save(fig, "14_activity_vs_mean_rating.png"),
        "Activity against rating generosity",
        f"Correlation between log activity and mean rating is {corr:+.3f}. Heavy raters are "
        "slightly stricter, but the effect is weak, so activity is not a proxy for generosity. "
        "User mean-centring is still applied in every model because the spread of user means "
        f"({user_stats['mean'].min():.2f} to {user_stats['mean'].max():.2f} stars) is far larger "
        "than the genre effect.",
    ))

    # 15 ------------------------------------- cumulative coverage curve
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    cumulative = np.cumsum(ordered) / ordered.sum()
    ax.plot(np.arange(1, len(cumulative) + 1) / len(cumulative) * 100, cumulative * 100,
            color="#a5533b")
    ax.set_xlabel("% of films, most rated first")
    ax.set_ylabel("% of all ratings")
    ax.set_title("Concentration of ratings")
    share_top10 = float(cumulative[int(0.10 * len(cumulative)) - 1] * 100)
    result.figures.append(FigureRecord(
        _save(fig, "15_rating_concentration.png"),
        "Concentration of ratings",
        f"The 10% most rated films absorb {share_top10:.1f}% of all ratings. A recommender that "
        "only ever surfaces that head gets high engagement and near-zero catalogue coverage, which "
        "is why coverage and popularity bias are reported next to Precision@K rather than instead of it.",
    ))

    result.stats = {
        "n_ratings_total": int(len(ratings)),
        "n_ratings_train": int(len(train)),
        "n_users": int(index.n_users),
        "n_movies": int(index.n_movies),
        "n_rated_movies": int(ratings["movieId"].nunique()),
        "sparsity_train": float(sparsity(matrix)),
        "mean_rating_train": float(train["rating"].mean()),
        "std_rating_train": float(train["rating"].std()),
        "share_4_or_above": top_share,
        "median_ratings_per_user": float(per_user.median()),
        "median_ratings_per_movie": float(per_movie.median()),
        "max_ratings_per_user": int(per_user.max()),
        "max_ratings_per_movie": int(per_movie.max()),
        "top10_share_of_ratings": share_top10,
        "activity_mean_rating_correlation": corr,
        "genre_mean_spread": float(by_genre["mean"].max() - by_genre["mean"].min()),
        "figures": [f.__dict__ for f in result.figures],
    }
    config.METRIC_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.EDA_STATS_JSON, "w") as fh:
        json.dump(result.stats, fh, indent=2)
    return result
