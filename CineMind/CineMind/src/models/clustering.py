"""Audience mining: K-Means on genre preference profiles.

Input is each user's mean-centred genre affinity vector (19 numbers). That choice
matters: clustering raw rating counts would just split heavy watchers from light
watchers. Clustering *centred* affinity splits people by what they reward, which
is the segmentation a content team can actually act on.

``k`` is chosen with the two standard diagnostics the brief asks for: inertia
(the elbow) and the silhouette coefficient. Both are computed on training users
only. No validation or test rating is involved.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .. import config


@dataclass
class ClusterDiagnostics:
    k_values: list[int]
    inertia: list[float]
    silhouette: list[float]

    def best_k(self) -> int:
        """k with the highest silhouette score (a peak is a defensible pick)."""
        return int(self.k_values[int(np.argmax(self.silhouette))])

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"k": self.k_values, "inertia": self.inertia, "silhouette": self.silhouette}
        )


@dataclass
class AudienceMiner:
    name: str = "K-Means Audience Mining"
    kind: str = "unsupervised"

    n_clusters: int = config.KMEANS_K
    feature_columns: list[str] = field(default_factory=list)
    scaler: StandardScaler | None = None
    model: KMeans | None = None
    labels: np.ndarray | None = None
    centroids: np.ndarray | None = None
    diagnostics: ClusterDiagnostics | None = None
    cluster_profiles: pd.DataFrame | None = None

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        profile_frame: pd.DataFrame,
        k_range: range = config.KMEANS_K_RANGE,
        n_clusters: int | None = None,
    ) -> "AudienceMiner":
        """Fit on a user x genre-affinity frame (index = userId)."""
        self.feature_columns = list(profile_frame.columns)
        values = profile_frame.to_numpy(dtype=np.float64)
        if values.shape[0] < 3:
            raise ValueError("Need at least three users to cluster.")

        self.scaler = StandardScaler()
        scaled = self.scaler.fit_transform(values)

        self.diagnostics = self._diagnose(scaled, k_range)
        self.n_clusters = int(n_clusters) if n_clusters is not None else self.diagnostics.best_k()

        self.model = KMeans(
            n_clusters=self.n_clusters, random_state=config.RANDOM_STATE, n_init=10
        )
        self.labels = self.model.fit_predict(scaled)
        self.centroids = self.model.cluster_centers_
        self.cluster_profiles = self._describe(profile_frame)
        return self

    @staticmethod
    def _diagnose(scaled: np.ndarray, k_range: range) -> ClusterDiagnostics:
        ks, inertia, sil = [], [], []
        for k in k_range:
            if k >= scaled.shape[0]:
                continue
            km = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10)
            labels = km.fit_predict(scaled)
            ks.append(int(k))
            inertia.append(float(km.inertia_))
            if len(set(labels)) > 1:
                sil.append(float(silhouette_score(scaled, labels)))
            else:
                sil.append(0.0)
        return ClusterDiagnostics(k_values=ks, inertia=inertia, silhouette=sil)

    def _describe(self, profile_frame: pd.DataFrame) -> pd.DataFrame:
        """Give every cluster a human name from its strongest genre affinities."""
        assert self.labels is not None
        raw = profile_frame.copy()
        raw["cluster"] = self.labels
        means = raw.groupby("cluster").mean()
        # Describe each cluster by what makes it different, not by what it shares
        # with every other cluster: the lift over the overall audience average.
        overall = profile_frame.mean()
        rows = []
        for cluster_id, row in means.iterrows():
            ordered = (row - overall).sort_values(ascending=False)
            top = [
                c.replace("mix_", "").replace("pref_", "").replace("_", " ")
                for c in ordered.index[:3]
                if ordered[c] > 0
            ]
            name = " / ".join(top) if top else "Mixed taste"
            rows.append(
                {
                    "cluster": int(cluster_id),
                    "label": f"C{cluster_id}: {name}",
                    "size": int((self.labels == cluster_id).sum()),
                    "top_genres": ", ".join(top) if top else "(none above average)",
                    "top_genre_affinity": float(ordered.iloc[0]) if len(ordered) else 0.0,
                    "lift": float(ordered.iloc[0]) if len(ordered) else 0.0,
                }
            )
        return pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)

    # ------------------------------------------------------------ interface
    def predict(self, profile: np.ndarray) -> int:
        assert self.model is not None and self.scaler is not None
        shaped = np.asarray(profile, dtype=np.float64).reshape(1, -1)
        return int(self.model.predict(self.scaler.transform(shaped))[0])

    def label_for(self, cluster_id: int) -> str:
        if self.cluster_profiles is None:
            return f"Cluster {cluster_id}"
        match = self.cluster_profiles[self.cluster_profiles["cluster"] == cluster_id]
        return str(match["label"].iloc[0]) if len(match) else f"Cluster {cluster_id}"
