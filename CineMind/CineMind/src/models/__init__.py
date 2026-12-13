"""Recommender models used by CineMind.

Every model exposes the same small contract so evaluation, the app and the
tests can treat them interchangeably:

``fit(train_df)``
    Learn from the training block only.
``rating_matrix()``
    ``(n_users, n_movies)`` predicted rating for every cell.
``ranking_matrix()``
    ``(n_users, n_movies)`` score where larger means "rank this higher".
``recommend(user_id, k, exclude=...)``
    Top-k ``(movie_id, score)`` pairs, skipping already-seen titles.
"""
from .baseline import GlobalMeanBaseline, PopularityBaseline
from .clustering import AudienceMiner
from .content_based import GenreContentFilter
from .item_cf import ItemCF
from .user_cf import UserCF

__all__ = [
    "GlobalMeanBaseline",
    "PopularityBaseline",
    "UserCF",
    "ItemCF",
    "GenreContentFilter",
    "AudienceMiner",
]
