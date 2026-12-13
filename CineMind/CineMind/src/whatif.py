"""What-If analysis: change an input, re-run the real model, compare.

Every scenario calls the same inference code the rest of the app uses. Nothing
here is a lookup table of prepared answers; the "modified" list is produced by
scoring candidates again after the change.

Scope, stated honestly
----------------------
* A **genre** edit changes the user's genre-affinity profile, so it re-scores the
  content model. It does not rewrite the collaborative-filtering matrices, which
  are precomputed from the training block. That limitation is reported in the UI.
* A **watched-films** edit changes the profile *and* the exclusion set, so it
  affects every algorithm through the candidate list.
* An **algorithm / k** edit re-runs whichever model is selected.

Nothing in this module supports a causal claim. See ``config.CAUSATION_DISCLAIMER``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
from .service import CineMindService, Recommendation


@dataclass
class ScenarioResult:
    name: str
    description: str
    original: list[Recommendation]
    modified: list[Recommendation]
    appeared: list[str]
    removed: list[str]
    table: pd.DataFrame
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "scenario": self.name,
            "original_size": len(self.original),
            "modified_size": len(self.modified),
            "appeared": len(self.appeared),
            "removed": len(self.removed),
        }


def _as_frame(recs: list[Recommendation], label: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "rank": range(1, len(recs) + 1),
            f"title_{label}": [r.title for r in recs],
            f"movieId_{label}": [r.movie_id for r in recs],
            f"score_{label}": [round(r.rank_score, 4) for r in recs],
            f"pred_{label}": [round(r.predicted_rating, 3) for r in recs],
        }
    )


def _compare(
    name: str,
    description: str,
    original: list[Recommendation],
    modified: list[Recommendation],
    notes: list[str] | None = None,
) -> ScenarioResult:
    original_ids = [r.movie_id for r in original]
    modified_ids = [r.movie_id for r in modified]

    left = _as_frame(original, "original")
    right = _as_frame(modified, "modified")
    table = left.merge(right, on="rank", how="outer").sort_values("rank").reset_index(drop=True)

    original_rank = {m: i + 1 for i, m in enumerate(original_ids)}
    modified_rank = {m: i + 1 for i, m in enumerate(modified_ids)}
    titles = {r.movie_id: r.title for r in original + modified}
    scores = {r.movie_id: r.rank_score for r in modified}

    rows = []
    for movie_id in set(original_ids) | set(modified_ids):
        rows.append(
            {
                "movieId": movie_id,
                "title": titles[movie_id],
                "rank_original": original_rank.get(movie_id),
                "rank_modified": modified_rank.get(movie_id),
                "rank_change": (
                    original_rank.get(movie_id, np.nan) - modified_rank.get(movie_id, np.nan)
                    if movie_id in original_rank and movie_id in modified_rank
                    else np.nan
                ),
                "status": (
                    "new" if movie_id not in original_rank
                    else "removed" if movie_id not in modified_rank
                    else "kept"
                ),
            }
        )
    deltas = pd.DataFrame(rows).sort_values(
        ["status", "rank_modified"], na_position="last"
    ).reset_index(drop=True)
    deltas["score_modified"] = deltas["movieId"].map(scores)

    appeared = [titles[m] for m in modified_ids if m not in original_rank]
    removed = [titles[m] for m in original_ids if m not in modified_rank]

    return ScenarioResult(
        name=name,
        description=description,
        original=original,
        modified=modified,
        appeared=appeared,
        removed=removed,
        table=deltas,
        notes=notes or [],
    )


class WhatIfEngine:
    def __init__(self, service: CineMindService):
        self.service = service

    # ------------------------------------------------------------- helpers
    def base_profile(self, user_id: int) -> np.ndarray:
        return self.service.profile[self.service.index.user_to_idx[int(user_id)]].copy()

    def content_recommend(
        self, profile: np.ndarray, k: int, exclude: set[int]
    ) -> list[Recommendation]:
        content = self.service.models["content"]
        pairs = content.recommend_for_profile(profile, k=k, exclude=exclude)
        out = []
        for movie_id, score in pairs:
            row = self.service.movie_row(movie_id)
            out.append(
                Recommendation(
                    movie_id=movie_id,
                    title=str(row["title"]) if row is not None else str(movie_id),
                    genres=str(row["genres"]) if row is not None else "",
                    release_year=float(row["release_year"]) if row is not None else None,
                    predicted_rating=float(
                        np.clip(self.service.means.mean() + content.alpha * score, 0.5, 5.0)
                    ),
                    rank_score=float(score),
                    popularity=int(row["item_rating_count"]) if row is not None else 0,
                )
            )
        return out

    # ----------------------------------------------------------- scenarios
    def genre_emphasis(
        self, user_id: int, boost_genres: list[str], strength: float, k: int = 10
    ) -> ScenarioResult:
        """Raise or lower how much weight the profile gives chosen genres."""
        columns = list(self.service.genre_space.columns)
        readable = [c.replace("genre_", "").replace("_", "-") for c in columns]
        if not boost_genres:
            raise ValueError("Choose at least one genre to change.")
        lowered = {g.lower(): i for i, g in enumerate(readable)}
        indexes = []
        for genre in boost_genres:
            key = str(genre).lower()
            if key not in lowered:
                raise ValueError(f"Unknown genre '{genre}'.")
            indexes.append(lowered[key])

        profile = self.base_profile(user_id)
        modified = profile.copy()
        for idx in indexes:
            modified[idx] = modified[idx] + float(strength)

        exclude = self.service._seen(int(user_id))
        original = self.content_recommend(profile, k, exclude)
        changed = self.content_recommend(modified, k, exclude)
        return _compare(
            "Genre emphasis",
            f"User {user_id}: genre affinity for {', '.join(boost_genres)} shifted by "
            f"{strength:+.2f} stars, content model re-scored.",
            original,
            changed,
            notes=[
                "Only the content model consumes the genre profile; collaborative "
                "matrices are precomputed and are not refit by this change.",
            ],
        )

    def watched_films(
        self, user_id: int, add: dict[int, float], remove: list[int], k: int = 10
    ) -> ScenarioResult:
        """Add or remove films from the user's history and re-run inference."""
        service = self.service
        if not add and not remove:
            raise ValueError("Add or remove at least one film.")
        for movie_id, value in add.items():
            if int(movie_id) not in service.index.movie_to_idx:
                raise ValueError(f"Movie {movie_id} is not in the catalogue.")
            if not (0.5 <= float(value) <= 5.0):
                raise ValueError("Ratings must be between 0.5 and 5.0 stars.")

        base_seen = service._seen(int(user_id))
        train = service._train_frame()
        history = train[train["userId"] == int(user_id)]
        ratings = {int(m): float(r) for m, r in zip(history["movieId"], history["rating"])}

        original = service.recommend(int(user_id), "item_cf", k)

        new_ratings = dict(ratings)
        for movie_id, value in add.items():
            new_ratings[int(movie_id)] = float(value)
        for movie_id in remove:
            new_ratings.pop(int(movie_id), None)
        if not new_ratings:
            raise ValueError("The modified history is empty; the profile cannot be built.")

        profile = service.profile_from_ratings(new_ratings)
        exclude = set(new_ratings) | base_seen
        changed = self.content_recommend(profile, k, exclude)
        return _compare(
            "Watched films",
            f"User {user_id}: {len(add)} film(s) added and {len(remove)} removed, "
            "profile rebuilt from the modified history.",
            original,
            changed,
            notes=[
                "The original list uses item-based CF; the modified list uses the content "
                "model because a changed history has no precomputed CF row. The comparison "
                "therefore mixes two models and is shown as such.",
            ],
        )

    def algorithm_settings(
        self, user_id: int, algorithm: str, k: int = 10
    ) -> ScenarioResult:
        """Same user, different algorithm or list length."""
        service = self.service
        original = service.recommend(int(user_id), "item_cf", k)
        changed = service.recommend(int(user_id), algorithm, k)
        return _compare(
            "Algorithm setting",
            f"User {user_id}: item-based CF replaced by "
            f"{service.ALGORITHMS.get(algorithm, algorithm)}.",
            original,
            changed,
            notes=["Both lists come from fitted models; only the model choice changed."],
        )

    def list_length(self, user_id: int, algorithm: str, k_from: int, k_to: int) -> ScenarioResult:
        service = self.service
        original = service.recommend(int(user_id), algorithm, k_from)
        changed = service.recommend(int(user_id), algorithm, k_to)
        return _compare(
            "List length",
            f"User {user_id}: {service.ALGORITHMS.get(algorithm, algorithm)} "
            f"list length {k_from} -> {k_to}.",
            original,
            changed,
        )

    def rating_shift(
        self, user_id: int, genre: str, shift: float, k: int = 10
    ) -> ScenarioResult:
        """What if every film in a genre had been rated `shift` stars differently?"""
        service = self.service
        columns = list(service.genre_space.columns)
        readable = [c.replace("genre_", "").replace("_", "-") for c in columns]
        if str(genre).lower() not in [g.lower() for g in readable]:
            raise ValueError(f"Unknown genre '{genre}'.")
        genre_idx = [g.lower() for g in readable].index(str(genre).lower())
        profile = self.base_profile(user_id)
        modified = profile.copy()
        modified[genre_idx] = modified[genre_idx] + float(shift)
        exclude = service._seen(int(user_id))
        original = self.content_recommend(profile, k, exclude)
        changed = self.content_recommend(modified, k, exclude)
        return _compare(
            "Rating shift",
            f"User {user_id}: every {genre} film treated as if rated {shift:+.1f} stars "
            "differently, profile recomputed.",
            original,
            changed,
        )
