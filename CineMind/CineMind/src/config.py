"""Central configuration for CineMind.

Every path and modelling constant lives here so the app, the training
pipeline, the tests and the report all agree on one source of truth.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CINEMIND_DATA_DIR", PROJECT_ROOT / "data" / "ml-latest-small"))
ARTIFACT_DIR = Path(os.environ.get("CINEMIND_ARTIFACT_DIR", PROJECT_ROOT / "artifacts"))
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
METRIC_DIR = REPORT_DIR / "metrics"

RATINGS_CSV = DATA_DIR / "ratings.csv"
MOVIES_CSV = DATA_DIR / "movies.csv"
TAGS_CSV = DATA_DIR / "tags.csv"
LINKS_CSV = DATA_DIR / "links.csv"

# Saved model artefacts
MODEL_BUNDLE = ARTIFACT_DIR / "cinemind_models.joblib"
PREP_BUNDLE = ARTIFACT_DIR / "preprocessing_bundle.joblib"
TRAIN_DF = ARTIFACT_DIR / "train_df.csv"
VAL_DF = ARTIFACT_DIR / "val_df.csv"
TEST_DF = ARTIFACT_DIR / "test_df.csv"
MOVIES_CLEAN = ARTIFACT_DIR / "movies_clean.csv"
ITEM_GENRES = ARTIFACT_DIR / "item_genres.csv"
ITEM_FEATURES = ARTIFACT_DIR / "item_features.csv"
USER_FEATURES = ARTIFACT_DIR / "user_features.csv"
R_TRAIN = ARTIFACT_DIR / "R_train.npz"
R_TRAIN_CENTERED = ARTIFACT_DIR / "R_train_centered.npz"
ITEM_TFIDF = ARTIFACT_DIR / "item_tfidf.npz"
X_USER_SCALED = ARTIFACT_DIR / "X_user_scaled.npy"
X_USER_SVD = ARTIFACT_DIR / "X_user_svd.npy"
METRICS_JSON = METRIC_DIR / "evaluation_metrics.json"
EDA_STATS_JSON = METRIC_DIR / "eda_stats.json"
INSIGHTS_JSON = METRIC_DIR / "insights.json"
TUNING_JSON = METRIC_DIR / "tuning_results.json"

# --------------------------------------------------------------------------
# Split / evaluation constants
# --------------------------------------------------------------------------
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# A rating at or above this value counts as a relevant item for Top-N ranking.
RELEVANCE_THRESHOLD = 4.0

TOP_K = 10
RANKING_K_VALUES = (5, 10, 20)

# --------------------------------------------------------------------------
# Model hyper-parameters (defaults; the tuner may override and record the pick)
# --------------------------------------------------------------------------
USER_CF_NEIGHBOURS = 40
ITEM_CF_NEIGHBOURS = 40
ITEM_SIM_TOP_N = 100          # neighbours kept per item when building the item-item matrix
ITEM_CF_SHRINKAGE = 100.0     # significance weighting for the item-item cosine
CONTENT_MIN_RATINGS = 5       # a user needs this many train ratings before genre affinity is trusted
BAYES_M_QUANTILE = 0.75       # m for the damped popularity prior
KMEANS_K_RANGE = range(2, 11)
KMEANS_K = 5
RANDOM_STATE = 42

# --------------------------------------------------------------------------
# App constants
# --------------------------------------------------------------------------
APP_TITLE = "CineMind"
APP_SUBTITLE = "Movie Recommendation & Audience Mining"
MIN_RATINGS_FOR_PERSONALISATION = 3
MAX_RECOMMENDATIONS = 50

# --------------------------------------------------------------------------
# Smart Assistant
# --------------------------------------------------------------------------
# The assistant is deterministic by default. If (and only if) an operator puts a
# key in the environment it may be used, and the active mode is reported in the
# UI. No key is required for any feature.
LLM_API_KEY_ENV = "CINEMIND_LLM_API_KEY"

CAUSATION_DISCLAIMER = (
    "What-If results show how the model's output changes when inputs change. "
    "They are counterfactual simulations of a fitted model, not evidence that "
    "changing a genre or a rating causes a change in real audience behaviour."
)
