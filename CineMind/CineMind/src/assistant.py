"""The Smart Assistant: natural-language questions over computed project data.

Mode: **deterministic, data-grounded** (the default, and the only mode that runs
without an API key).

How it works
------------
1. The question is normalised and matched against a fixed set of intents by
   keyword patterns.
2. The matching intent calls the same service functions the rest of the app uses,
   so every number in an answer is read from the fitted models, the training
   block, or the saved metrics file.
3. If nothing matches, or a required entity (a user id, a film title) cannot be
   resolved, the assistant says so and lists what it can answer. It never fills
   the gap with invented content.

No language model is called. ``assistant_mode()`` reports which mode is active so
the UI can show it.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .service import CineMindService


@dataclass
class AssistantAnswer:
    text: str
    intent: str
    data: pd.DataFrame | None = None
    evidence: str = ""


def assistant_mode() -> str:
    """Which assistant is answering. Always deterministic here."""
    if os.environ.get(config.LLM_API_KEY_ENV):
        return "deterministic (data-grounded) - an API key is present but unused"
    return "deterministic (data-grounded)"


class SmartAssistant:
    SUPPORTED = [
        "How many users, films and ratings are in the data?",
        "What is the sparsity of the rating matrix?",
        "What are the highest rated films with at least 50 ratings?",
        "What are the most popular films?",
        "What are the best Comedy films?",
        "Recommend films for user 42",
        "What does user 42 like?",
        "Which audience segment is user 42 in?",
        "Describe the audience segments",
        "Which model has the best RMSE?",
        "Which model has the best NDCG@10?",
        "Tell me about Toy Story",
        "Which films are similar to Toy Story?",
        "What is the average rating by genre?",
        "How many films are in each genre?",
    ]

    def __init__(self, service: CineMindService):
        self.service = service
        self.train = service._train_frame()
        self._item_stats = (
            self.train.groupby("movieId")["rating"].agg(["count", "mean"]).reset_index()
        )

    # ----------------------------------------------------------- utilities
    @staticmethod
    def _extract_user(question: str) -> int | None:
        match = re.search(r"user\s*(?:id\s*)?#?\s*(\d{1,6})", question, re.IGNORECASE)
        if match:
            return int(match.group(1))
        match = re.search(r"\b(?:for|about)\s+(\d{1,6})\b", question, re.IGNORECASE)
        return int(match.group(1)) if match else None

    def _find_movie(self, question: str) -> pd.Series | None:
        lowered = question.lower()
        titles = self.service.movies["title"].tolist()
        best = None
        for title in titles:
            base = re.sub(r"\s*\(\d{4}\)\s*$", "", title).strip().lower()
            if len(base) < 3:
                continue
            if base in lowered:
                if best is None or len(base) > len(
                    re.sub(r"\s*\(\d{4}\)\s*$", "", best).strip()
                ):
                    best = title
        if best is None:
            return None
        return self.service.movies[self.service.movies["title"] == best].iloc[0]

    def _find_genre(self, question: str) -> str | None:
        lowered = question.lower()
        for genre in self.service.genres():
            if genre.lower() in lowered:
                return genre
        return None

    def _top_rated(self, minimum: int, limit: int = 10, genre: str | None = None) -> pd.DataFrame:
        stats = self._item_stats.merge(
            self.service.movies[["movieId", "title", "genres"]], on="movieId", how="right"
        )
        stats = stats[stats["count"] >= minimum]
        if genre:
            stats = stats[stats["genres"].str.contains(genre, case=False, na=False)]
        stats = stats.sort_values(["mean", "count"], ascending=[False, False]).head(limit)
        stats = stats.rename(columns={"count": "ratings", "mean": "mean_rating"})
        return stats[["title", "genres", "ratings", "mean_rating"]].reset_index(drop=True)

    # -------------------------------------------------------------- answer
    def answer(self, question: str) -> AssistantAnswer:
        q = (question or "").strip()
        if not q:
            return AssistantAnswer(
                "Ask me about the data, a film, a user, a segment, or a model. "
                "For example: " + self.SUPPORTED[2],
                intent="empty",
            )
        lowered = q.lower()

        # ---- dataset facts
        if any(w in lowered for w in ("how many", "number of")) and any(
            w in lowered for w in ("user", "rating", "film", "movie")
        ):
            facts = self.service.dataset_facts()
            if "genre" in lowered:
                counts = self.service.movies.assign(
                    genre_list=self.service.movies["genres"].str.split("|")
                ).explode("genre_list")
                table = (
                    counts.groupby("genre_list").size().sort_values(ascending=False)
                    .rename("films").reset_index().rename(columns={"genre_list": "genre"})
                )
                return AssistantAnswer(
                    f"The catalogue has {len(table)} genre labels. The largest is "
                    f"{table.iloc[0]['genre']} with {int(table.iloc[0]['films'])} films.",
                    intent="genre_counts",
                    data=table,
                    evidence="Computed from movies.csv (genre counts, multi-label so a film can appear more than once).",
                )
            text = (
                f"The dataset has {facts.get('n_ratings', 0):,} ratings from "
                f"{facts.get('n_users', 0):,} users on {facts.get('n_movies', 0):,} films, "
                f"of which {facts.get('n_rated_movies', 0):,} were rated at least once. "
                f"The training matrix is {facts.get('sparsity', 0) * 100:.2f}% empty."
            )
            return AssistantAnswer(
                text,
                intent="dataset_facts",
                evidence="Computed in src/train_all.py and stored in reports/metrics/evaluation_metrics.json.",
            )

        if "sparsity" in lowered or "sparse" in lowered:
            facts = self.service.dataset_facts()
            return AssistantAnswer(
                f"The training rating matrix is {facts.get('sparsity', 0) * 100:.2f}% sparse "
                f"({facts.get('n_users', 0)} users x {facts.get('n_movies', 0)} films, "
                "only observed ratings stored).",
                intent="sparsity",
                evidence="1 - nnz/(users x films) on the training block only.",
            )

        # ---- model comparison
        if any(w in lowered for w in ("model", "algorithm", "rmse", "ndcg", "best perform")):
            table = self.service.metrics_table()
            if "ndcg" in lowered:
                best = table.loc[table["sampled_ndcg@10"].idxmax()]
                return AssistantAnswer(
                    f"{best['model']} has the best sampled NDCG@10 on the test set at "
                    f"{best['sampled_ndcg@10']:.4f}, ahead of "
                    f"{table.sort_values('sampled_ndcg@10', ascending=False).iloc[1]['model']} "
                    f"at {table.sort_values('sampled_ndcg@10', ascending=False).iloc[1]['sampled_ndcg@10']:.4f}.",
                    intent="model_ndcg",
                    data=table[["model", "sampled_ndcg@10", "sampled_hit_rate@10"]],
                    evidence="reports/metrics/evaluation_metrics.json, test block, protocol: 1 relevant + 99 sampled negatives.",
                )
            best = table.loc[table["rmse"].idxmin()]
            return AssistantAnswer(
                f"{best['model']} has the lowest test RMSE at {best['rmse']:.4f}. "
                f"The global-mean baseline sits at "
                f"{table.loc[table['key'] == 'baseline_mean', 'rmse'].iloc[0]:.4f}.",
                intent="model_rmse",
                data=table[["model", "rmse", "mae"]],
                evidence="reports/metrics/evaluation_metrics.json, held-out test block.",
            )

        # ---- audience segments
        if any(w in lowered for w in ("segment", "cluster", "audience")):
            user_id = self._extract_user(q)
            summary = self.service.cluster_summary()
            if user_id is not None:
                cluster = self.service.user_cluster(user_id)
                if cluster is None:
                    return AssistantAnswer(
                        f"User {user_id} is not in the dataset, so I cannot place them in a segment.",
                        intent="cluster_user_missing",
                    )
                label = self.service.audience.label_for(cluster)
                members = self.service.cluster_members(cluster)
                return AssistantAnswer(
                    f"User {user_id} belongs to segment {label}, which has {len(members)} users. "
                    f"Its strongest genre affinities are {summary.loc[summary['cluster'] == cluster, 'top_genres'].iloc[0]}.",
                    intent="cluster_user",
                    data=summary,
                    evidence="K-Means fitted on the genre watch-mix profile of training users.",
                )
            lines = [
                f"{row['label']} - {row['size']} users, strongest in {row['top_genres']}"
                for _, row in summary.iterrows()
            ]
            return AssistantAnswer(
                "The audience splits into "
                f"{len(summary)} segments:\n- " + "\n- ".join(lines),
                intent="cluster_summary",
                data=summary,
                evidence="K-Means on standardised genre watch-mix profiles; k chosen by silhouette.",
            )

        # ---- similar films
        if "similar" in lowered or "like " in lowered:
            movie = self._find_movie(q)
            if movie is None:
                return AssistantAnswer(
                    "I could not match a film title in that question. Try naming a film "
                    "exactly as it appears in the catalogue, for example: Which films are "
                    "similar to Toy Story?",
                    intent="similar_unresolved",
                )
            pairs = self.service.similar_movies(int(movie["movieId"]), k=10)
            rows = self.service.movie_titles([m for m, _ in pairs])
            rows["similarity"] = [round(s, 4) for _, s in pairs]
            return AssistantAnswer(
                f"The item-item model's closest neighbours for {movie['title']} are "
                f"{rows.iloc[0]['title']} (similarity {rows.iloc[0]['similarity']:.3f}) and "
                f"{rows.iloc[1]['title']} ({rows.iloc[1]['similarity']:.3f}).",
                intent="similar_movies",
                data=rows,
                evidence="Adjusted-cosine item similarities with significance weighting, from the fitted item-CF model.",
            )

        # ---- tell me about a film
        if any(w in lowered for w in ("tell me about", "info about", "what is the rating of")):
            movie = self._find_movie(q)
            if movie is None:
                return AssistantAnswer(
                    "I could not match that title to the catalogue.", intent="movie_unresolved"
                )
            stats = self._item_stats[self._item_stats["movieId"] == movie["movieId"]]
            count = int(stats["count"].iloc[0]) if len(stats) else 0
            mean = float(stats["mean"].iloc[0]) if len(stats) else float("nan")
            return AssistantAnswer(
                f"{movie['title']} ({movie['genres']}) has {count} training ratings with a "
                f"mean of {mean:.2f} stars and a damped popularity score of "
                f"{float(movie['bayesian_score']):.2f}.",
                intent="movie_info",
                evidence="Training-block item statistics from item_features.",
            )

        # ---- genre average rating
        if "genre" in lowered and ("average" in lowered or "mean" in lowered or "rating by" in lowered):
            exploded = self.service.movies.assign(
                genre_list=self.service.movies["genres"].str.split("|")
            ).explode("genre_list")
            merged = self.train.merge(
                exploded[["movieId", "genre_list"]], on="movieId", how="left"
            )
            table = (
                merged.groupby("genre_list")["rating"]
                .agg(["mean", "count"])
                .sort_values("mean", ascending=False)
                .rename(columns={"mean": "mean_rating", "count": "ratings"})
                .reset_index()
                .rename(columns={"genre_list": "genre"})
            )
            top = table.iloc[0]
            return AssistantAnswer(
                f"{top['genre']} has the highest mean training rating at {top['mean_rating']:.3f} "
                f"stars across {int(top['ratings']):,} ratings. The lowest is "
                f"{table.iloc[-1]['genre']} at {table.iloc[-1]['mean_rating']:.3f}.",
                intent="genre_rating",
                data=table,
                evidence="Training block only; a film counts once per genre it carries.",
            )

        # ---- recommendations for a user
        if "recommend" in lowered or "suggest" in lowered:
            user_id = self._extract_user(q)
            if user_id is None:
                return AssistantAnswer(
                    "Which user should I recommend for? Include the id, for example: "
                    "Recommend films for user 42.",
                    intent="recommend_missing_user",
                )
            if self.service.user_cluster(user_id) is None:
                return AssistantAnswer(
                    f"User {user_id} is not in the dataset (valid ids run "
                    f"{int(self.service.user_ids.min())}-{int(self.service.user_ids.max())}).",
                    intent="recommend_unknown_user",
                )
            recs = self.service.recommend(user_id, "item_cf", k=5)
            rows = pd.DataFrame(
                [
                    {
                        "title": r.title,
                        "genres": r.genres,
                        "predicted_rating": round(r.predicted_rating, 2),
                    }
                    for r in recs
                ]
            )
            return AssistantAnswer(
                f"For user {user_id}, the item-based model's top pick is {recs[0].title} "
                f"(predicted {recs[0].predicted_rating:.2f} stars), followed by "
                f"{recs[1].title} and {recs[2].title}.",
                intent="recommend_user",
                data=rows,
                evidence="Item-based CF, trained on the training block; films the user already rated are excluded.",
            )

        # ---- what does a user like
        if "what does" in lowered and "like" in lowered:
            user_id = self._extract_user(q)
            if user_id is None or self.service.user_cluster(user_id) is None:
                return AssistantAnswer(
                    "Include a valid user id, for example: What does user 42 like?",
                    intent="taste_missing_user",
                )
            history = self.train[self.train["userId"] == int(user_id)]
            top = history.sort_values("rating", ascending=False).head(5)
            rows = self.service.movie_titles(top["movieId"].tolist())
            rows["their_rating"] = top["rating"].to_numpy()
            genres = (
                self.service.movies[self.service.movies["movieId"].isin(history["movieId"])]["genres"]
                .str.split("|").explode().value_counts().head(3)
            )
            return AssistantAnswer(
                f"User {user_id} has rated {len(history)} films, averaging "
                f"{history['rating'].mean():.2f} stars. Their most-watched genres are "
                f"{', '.join(genres.index.tolist())}. Their highest rating is "
                f"{top['rating'].max():.1f} for {rows.iloc[0]['title']}.",
                intent="user_taste",
                data=rows,
                evidence="Training block history for that user.",
            )

        # ---- popular / highest rated
        if "popular" in lowered or "most rated" in lowered or "most watched" in lowered:
            stats = self._item_stats.merge(
                self.service.movies[["movieId", "title", "genres"]], on="movieId", how="right"
            ).sort_values("count", ascending=False).head(10)
            stats = stats.rename(columns={"count": "ratings", "mean": "mean_rating"})
            return AssistantAnswer(
                f"{stats.iloc[0]['title']} is the most rated film with "
                f"{int(stats.iloc[0]['ratings']):,} training ratings.",
                intent="popular",
                data=stats[["title", "genres", "ratings", "mean_rating"]].reset_index(drop=True),
                evidence="Training-block rating counts.",
            )

        if any(w in lowered for w in ("highest rated", "best", "top rated", "top-rated")):
            genre = self._find_genre(q)
            minimum = 50
            match = re.search(r"(?:at least|min(?:imum)?|>=?)\s*(\d{1,5})", lowered)
            if match:
                minimum = int(match.group(1))
            table = self._top_rated(minimum, limit=10, genre=genre)
            if table.empty:
                return AssistantAnswer(
                    f"No film in {genre or 'the catalogue'} has {minimum} ratings.",
                    intent="top_rated_empty",
                )
            scope = f" in {genre}" if genre else ""
            return AssistantAnswer(
                f"The highest rated{scope} films with at least {minimum} ratings start with "
                f"{table.iloc[0]['title']} at {table.iloc[0]['mean_rating']:.2f} stars "
                f"from {int(table.iloc[0]['ratings'])} ratings.",
                intent="top_rated",
                data=table,
                evidence=f"Training-block mean rating, minimum {minimum} ratings to stop one-off 5-star films topping the list.",
            )

        # ---- fallback
        return AssistantAnswer(
            "I can only answer from the project's own computed data, and I could not match "
            "that question to anything I can compute. Here is what I can answer:\n- "
            + "\n- ".join(self.SUPPORTED),
            intent="fallback",
            evidence="No intent matched; no answer was generated.",
        )
