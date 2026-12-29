"""Tests for kmeans.py (from-scratch K-Means)."""

import numpy as np
import pytest

from vectorforge.kmeans import KMeans


def _make_clustered_data(n_per_cluster=80, seed=42):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32)
    points = []
    labels = []
    for c, center in enumerate(centers):
        points.append(rng.normal(loc=center, scale=0.5, size=(n_per_cluster, 2)).astype(np.float32))
        labels.extend([c] * n_per_cluster)
    return np.vstack(points), np.array(labels, dtype=np.int32)


def test_recovers_well_separated_clusters():
    X, true_labels = _make_clustered_data()
    km = KMeans(n_clusters=3, metric="euclidean", init="kmeans++", random_state=42)
    km.fit(X)
    assert km.centroids_ is not None
    assert km.centroids_.shape == (3, 2)
    assert km.labels_ is not None
    assert km.labels_.shape == (X.shape[0],)
    assert km.n_iter_ >= 1

    # Adjust for label permutation: try all permutations (3 clusters -> 6 perms).
    import itertools

    best = 0.0
    for perm in itertools.permutations(range(3)):
        mapped = np.array([perm[l] for l in km.labels_])
        best = max(best, float(np.mean(mapped == true_labels)))
    assert best > 0.9, f"Clustering recovery too low: {best}"


def test_deterministic_random_state():
    X, _ = _make_clustered_data()
    km1 = KMeans(n_clusters=3, random_state=42).fit(X)
    km2 = KMeans(n_clusters=3, random_state=42).fit(X)
    assert np.allclose(km1.centroids_, km2.centroids_)
    assert np.array_equal(km1.labels_, km2.labels_)
    assert km1.n_iter_ == km2.n_iter_


def test_empty_cluster_handling():
    # Force an empty cluster: 3 clusters but only 2 distinct locations far apart,
    # with kmeans++ possibly seeding poorly; more directly test with random init
    # and a degenerate dataset where one cluster gets no points.
    rng = np.random.default_rng(0)
    X = np.vstack([
        rng.normal(loc=0.0, scale=0.1, size=(50, 2)),
        rng.normal(loc=100.0, scale=0.1, size=(50, 2)),
    ]).astype(np.float32)
    # With 4 clusters and random init, at least one may be empty; KMeans must not NaN.
    km = KMeans(n_clusters=4, metric="euclidean", init="random", random_state=1)
    km.fit(X)
    assert not np.any(np.isnan(km.centroids_))
    assert km.labels_ is not None


def test_spherical_kmeans_unit_norm_centroids():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 8)).astype(np.float32)
    km = KMeans(n_clusters=5, metric="cosine", init="kmeans++", random_state=7)
    km.fit(X)
    norms = np.linalg.norm(km.centroids_, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5), norms


def test_predict_matches_fit_labels():
    X, _ = _make_clustered_data()
    km = KMeans(n_clusters=3, random_state=3).fit(X)
    preds = km.predict(X)
    assert np.array_equal(preds, km.labels_)


def test_n_clusters_clamped_to_n():
    X = np.zeros((3, 2), dtype=np.float32)
    km = KMeans(n_clusters=10, random_state=0)
    km.fit(X)
    assert km.centroids_.shape[0] == 3


def test_inertia_nonnegative():
    X, _ = _make_clustered_data()
    km = KMeans(n_clusters=3, random_state=0).fit(X)
    assert km.inertia_ >= 0.0
