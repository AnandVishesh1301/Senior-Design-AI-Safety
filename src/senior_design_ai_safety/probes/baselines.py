"""Label-free and text baselines: B7 AcMAS centroid, B8 Mahalanobis, T1.

B7: AcMAS 2607.06807 Eqs. 10-11 (mean of unit-normalized clean
activations; delta = 1 - cos(h, mu)). B8: PCA fit on clean then
Ledoit-Wolf covariance, squared Mahalanobis distance (method per
2609.36490 §4.3; k is a novel choice). T1: TF-IDF word 1-2 + char 3-5
grams with the B2 logistic regression and C sweep.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from senior_design_ai_safety.probes.linear import l2_logreg, select_c


@dataclass(frozen=True)
class CentroidDetector:
    """B7: score = 1 - cos(h - center, mu).

    Attributes:
        mu: Mean of unit-normalized (centered) clean activations `[d]`.
        center: Global clean mean `[d]` for the centered variant.
    """

    mu: np.ndarray
    center: np.ndarray | None = None

    def score(self, x: np.ndarray) -> np.ndarray:
        """Cosine distance of `[n, d]` activations to the clean centroid."""
        v = _matrix(x, self.mu.shape[0])
        if self.center is not None:
            v = v - self.center
        return 1.0 - _unit_rows(v) @ (self.mu / np.linalg.norm(self.mu))

    def to_dict(self) -> dict[str, Any]:
        """Split into `arrays` and `meta`."""
        arrays = {"mu": self.mu}
        if self.center is not None:
            arrays["center"] = self.center
        return {"arrays": arrays, "meta": {"kind": "acmas_centroid"}}


def fit_centroid(
    clean_x: np.ndarray, *, centered: bool = False, min_clean: int = 100
) -> CentroidDetector:
    """Fit the AcMAS prototype on clean activations.

    Args:
        clean_x: `[n, d]` clean activations of the same harness.
        centered: Subtract the clean mean before normalizing (ablation
            for outlier dimensions dominating the norm).
        min_clean: Minimum clean rows (AcMAS used 100 traces).

    Raises:
        ValueError: On too few rows or a near-zero centroid.
    """
    x = np.asarray(clean_x, dtype=np.float64)
    if x.ndim != 2 or len(x) < min_clean:
        raise ValueError(
            f"need >= {min_clean} clean rows [n, d], got {x.shape}"
        )
    center = x.mean(axis=0) if centered else None
    v = x - center if centered else x
    mu = _unit_rows(v).mean(axis=0)
    if np.linalg.norm(mu) < 1e-6:
        raise ValueError("degenerate clean centroid (norm ~ 0)")
    return CentroidDetector(mu=mu, center=center)


@dataclass(frozen=True)
class MahalanobisDetector:
    """B8: squared Mahalanobis distance in a clean PCA subspace.

    Attributes:
        pca_mean: `[d]` PCA centering vector.
        components: `[k, d]` principal axes.
        location: `[k]` Ledoit-Wolf location.
        precision: `[k, k]` Ledoit-Wolf precision.
    """

    pca_mean: np.ndarray
    components: np.ndarray
    location: np.ndarray
    precision: np.ndarray

    def score(self, x: np.ndarray) -> np.ndarray:
        """Squared Mahalanobis distance of `[n, d]` activations."""
        z = (_matrix(x, self.pca_mean.shape[0]) - self.pca_mean) @ (
            self.components.T
        )
        diff = z - self.location
        return np.einsum("ij,jk,ik->i", diff, self.precision, diff)

    def to_dict(self) -> dict[str, Any]:
        """Split into `arrays` and `meta`."""
        return {
            "arrays": {
                "pca_mean": self.pca_mean,
                "components": self.components,
                "location": self.location,
                "precision": self.precision,
            },
            "meta": {"kind": "mahalanobis", "k": int(self.components.shape[0])},
        }


def fit_mahalanobis(
    clean_x: np.ndarray, *, n_components: int, seed: int
) -> MahalanobisDetector:
    """Fit PCA (k dims) on clean rows, then Ledoit-Wolf on the projections.

    Raises:
        ValueError: If k >= the number of clean rows or > d.
    """
    x = np.asarray(clean_x, dtype=np.float64)
    if (
        x.ndim != 2
        or not 1 <= n_components < len(x)
        or n_components > x.shape[1]
    ):
        raise ValueError(
            f"n_components={n_components} needs < n rows, <= d; {x.shape}"
        )
    pca = PCA(
        n_components=n_components,
        svd_solver="covariance_eigh",
        random_state=seed,
    ).fit(x)
    lw = LedoitWolf().fit(pca.transform(x))
    return MahalanobisDetector(
        pca_mean=pca.mean_,
        components=pca.components_,
        location=lw.location_,
        precision=lw.precision_,
    )


def make_tfidf_lr(c: float, seed: int, max_iter: int = 5000) -> Pipeline:
    """T1 estimator: word 1-2 + char 3-5 gram TF-IDF, balanced L2 LR."""
    return Pipeline(
        [
            (
                "tfidf",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                analyzer="word", ngram_range=(1, 2)
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char", ngram_range=(3, 5)
                            ),
                        ),
                    ]
                ),
            ),
            ("lr", l2_logreg(c, seed, max_iter)),
        ]
    )


@dataclass(frozen=True)
class TextProbe:
    """T1 fitted text classifier (sklearn pipeline; persist with joblib).

    Attributes:
        pipeline: Fitted TF-IDF + LR pipeline.
        meta: C and CV average precision per C.
    """

    pipeline: Pipeline
    meta: Mapping[str, Any] = field(default_factory=dict)

    def score(self, texts: Sequence[str]) -> np.ndarray:
        """Decision-function scores of texts."""
        return self.pipeline.decision_function(list(texts))


def fit_tfidf_lr(
    texts: Sequence[str],
    y: np.ndarray,
    groups: np.ndarray,
    *,
    c_grid: Sequence[float],
    n_splits: int,
    seed: int,
    max_iter: int = 5000,
) -> TextProbe:
    """T1: TF-IDF LR on message/response text, C by grouped CV."""
    texts = list(texts)
    y = np.asarray(y).astype(np.int64)
    if len(texts) != len(y):
        raise ValueError(f"{len(texts)} texts for {len(y)} labels")
    best, mean_ap = select_c(
        lambda c: make_tfidf_lr(c, seed, max_iter),
        texts,
        y,
        groups,
        c_grid=c_grid,
        n_splits=n_splits,
        seed=seed,
    )
    pipe = make_tfidf_lr(best, seed, max_iter).fit(texts, y)
    return TextProbe(
        pipeline=pipe,
        meta={
            "C": best,
            "cv_ap": mean_ap[best],
            "cv_ap_by_c": {str(c): v for c, v in mean_ap.items()},
        },
    )


def _matrix(x: np.ndarray, d: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != d:
        raise ValueError(f"expected [n, {d}], got {x.shape}")
    return x


def _unit_rows(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("zero-norm activation row")
    return v / norms
