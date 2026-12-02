"""Train-only PCA and linear CCA utilities for the correlation notebook."""

from __future__ import annotations

import hashlib

import numpy as np
from sklearn.decomposition import PCA

from study.dataset import ConfigurationDataset


def matrix_features(matrix, *, diagonal=True):
    """Upper triangle; append imaginary parts instead of discarding them."""
    value = np.asarray(matrix)
    rows, columns = np.triu_indices(value.shape[-1], k=0 if diagonal else 1)
    features = value[..., rows, columns]
    if np.iscomplexobj(features):
        return np.concatenate((features.real, features.imag), axis=-1)
    return features


def load_features(path, *, canonicalize=True):
    dataset = ConfigurationDataset(path)
    if dataset.manifest["status"] != "complete":
        raise ValueError("complete the dataset before correlation analysis")
    count = len(dataset)
    n, m = dataset.problem.n_points, len(dataset.problem.frequencies)
    result = {
        "V": np.empty((count, n * (n - 1) // 2)),
        "H": np.empty((count, n * (n - 1) // 2)),
        "chi_by_frequency": np.empty((count, m, n * (n + 1))),
        "spectrum": np.empty((count, m)),
    }
    occupancies = set()
    for index, record in enumerate(dataset.records):
        file = dataset.path / record["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"checksum mismatch: {file}")
        sample = dataset[index]
        positions = sample["positions"]
        occupancy = tuple(sorted(map(tuple, positions.T.tolist())))
        if occupancy in occupancies:
            raise ValueError("duplicate occupancy: use a group split before analyzing this dataset")
        occupancies.add(occupancy)
        order = np.lexsort(tuple(positions[::-1])) if canonicalize else np.arange(n)
        for key in ("V", "H"):
            matrix = sample[key][np.ix_(order, order)]
            result[key][index] = matrix_features(matrix, diagonal=False)
        chi = sample["susceptibility"][:, order][:, :, order]
        result["chi_by_frequency"][index] = matrix_features(chi)
        result["spectrum"][index] = sample["spectrum"]
    result["susceptibility"] = result["chi_by_frequency"].reshape(count, -1)
    result["frequencies"] = np.asarray(dataset.problem.frequencies)
    result["dataset"] = dataset
    result["config_ids"] = np.array([record["config_id"] for record in dataset.records])
    return result


def column_correlations(x, y):
    """Signed Pearson correlation of corresponding score columns; constant -> NaN."""
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("scores must be equal-sized 2D arrays")
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    denominator = np.linalg.norm(xc, axis=0) * np.linalg.norm(yc, axis=0)
    return np.divide(
        (xc * yc).sum(axis=0), denominator,
        out=np.full(x.shape[1], np.nan), where=denominator > 0,
    ).clip(-1, 1)


class FeatureProjector:
    """Remove constants, standardize, then truncate PCA; fit on train rows only."""

    def __init__(self, max_components=20, seed=42):
        self.max_components, self.seed = max_components, seed

    def fit(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("features must be a finite 2D real array")
        if not isinstance(self.max_components, int) or self.max_components < 1:
            raise ValueError("max_components must be a positive integer")
        mean, scale = x.mean(axis=0), x.std(axis=0)
        self.keep = scale > max(float(scale.max(initial=0)) * 1e-12, np.finfo(float).tiny)
        if not self.keep.any():
            raise ValueError("no varying training features")
        self.mean, self.scale = mean[self.keep], scale[self.keep]
        scaled = (x[:, self.keep] - self.mean) / self.scale
        components = min(self.max_components, scaled.shape[1], scaled.shape[0] - 2)
        if components < 1:
            raise ValueError("not enough training configurations for PCA/CCA")
        self.pca = PCA(
            n_components=components, svd_solver="randomized", iterated_power=4,
            random_state=self.seed,
        ).fit(scaled)
        singular = self.pca.singular_values_
        self.components = singular > singular[0] * 1e-10
        self.explained_variance = float(self.pca.explained_variance_ratio_[self.components].sum())
        return self

    def transform(self, x):
        scaled = (np.asarray(x)[:, self.keep] - self.mean) / self.scale
        return self.pca.transform(scaled)[:, self.components]


class LinearCCA:
    """Ordinary CCA via covariance whitening and SVD, with rank guards.

    PCA truncation happens outside this class. No iterative solver or ridge
    penalty is used; the small PCA subspaces make the fitted covariances tractable.
    """

    def __init__(self, n_components=3):
        self.n_components = n_components

    def fit(self, x, y):
        x, y = np.asarray(x), np.asarray(y)
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 3:
            raise ValueError("CCA requires paired 2D arrays with at least three rows")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("CCA inputs must be finite")
        self.x_mean, self.y_mean = x.mean(axis=0), y.mean(axis=0)
        x, y = x - self.x_mean, y - self.y_mean

        def whitener(values):
            eigenvalues, eigenvectors = np.linalg.eigh(values.T @ values / (len(values) - 1))
            threshold = max(float(eigenvalues.max(initial=0)) * 1e-10, np.finfo(float).tiny)
            keep = eigenvalues > threshold
            if not keep.any():
                raise ValueError("CCA has no varying directions")
            return eigenvectors[:, keep] / np.sqrt(eigenvalues[keep])

        wx, wy = whitener(x), whitener(y)
        covariance = wx.T @ (x.T @ y / (len(x) - 1)) @ wy
        u, singular_values, vh = np.linalg.svd(covariance, full_matrices=False)
        count = min(self.n_components, len(singular_values))
        if count < 1:
            raise ValueError("n_components must be positive")
        self.x_weights = wx @ u[:, :count]
        self.y_weights = wy @ vh.T[:, :count]
        self.training_roots = singular_values[:count].clip(0, 1)
        return self

    def transform(self, x, y):
        return ((x - self.x_mean) @ self.x_weights, (y - self.y_mean) @ self.y_weights)


def fit_cca(x, y, train, test, *, pca_components=20, cca_components=3, seed=42):
    px = FeatureProjector(pca_components, seed).fit(x[train])
    py = FeatureProjector(pca_components, seed).fit(y[train])
    x_train, x_test = px.transform(x[train]), px.transform(x[test])
    y_train, y_test = py.transform(y[train]), py.transform(y[test])
    model = LinearCCA(cca_components).fit(x_train, y_train)
    train_scores, test_scores = model.transform(x_train, y_train), model.transform(x_test, y_test)
    return {
        "model": model, "x_projector": px, "y_projector": py,
        "x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test,
        "train_scores": train_scores, "test_scores": test_scores,
        "train_correlations": column_correlations(*train_scores),
        "test_correlations": column_correlations(*test_scores),
    }


def permutation_null(fit, *, repetitions=99, seed=123):
    """Refit CCA after shuffling Y independently within train and test splits.

    Unsupervised train-fitted projectors stay fixed. The first component is
    selected on permuted training data; its held-out score is then evaluated.
    """
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(repetitions):
        train_y = fit["y_train"][rng.permutation(len(fit["y_train"]))]
        test_y = fit["y_test"][rng.permutation(len(fit["y_test"]))]
        model = LinearCCA(1).fit(fit["x_train"], train_y)
        null.append(column_correlations(*model.transform(fit["x_test"], test_y))[0])
    return np.asarray(null)
