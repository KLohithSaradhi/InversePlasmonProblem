import unittest

import numpy as np
from sklearn.cross_decomposition import CCA

from explore.fastmap_distance.correlation import (
    FeatureProjector, LinearCCA, column_correlations, fit_cca,
    matrix_features, permutation_null,
)


class CorrelationTests(unittest.TestCase):
    def test_complex_features_preserve_imaginary_parts_and_triangle(self):
        matrix = np.array([[1 + 2j, 3 + 4j], [3 + 4j, 5 + 6j]])
        np.testing.assert_array_equal(matrix_features(matrix), [1, 3, 5, 2, 4, 6])
        np.testing.assert_array_equal(matrix_features(matrix.real, diagonal=False), [3])

    def test_cca_agrees_with_sklearn_on_full_rank_data(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(500, 4))
        y = x @ rng.normal(size=(4, 3)) + rng.normal(size=(500, 3)) * 0.4
        actual = LinearCCA(3).fit(x, y)
        expected = CCA(n_components=3, scale=False, max_iter=5000, tol=1e-12).fit(x, y)
        expected_correlations = column_correlations(*expected.transform(x, y))
        np.testing.assert_allclose(actual.training_roots, expected_correlations, rtol=1e-5, atol=1e-6)

    def test_train_only_preprocessing_and_signed_holdout_scores(self):
        rng = np.random.default_rng(6)
        latent = rng.normal(size=(240, 3))
        x = latent @ rng.normal(size=(3, 9)) + 0.01 * rng.normal(size=(240, 9))
        y = latent @ rng.normal(size=(3, 7)) + 0.01 * rng.normal(size=(240, 7))
        train, test = np.arange(180), np.arange(180, 240)
        fit = fit_cca(x, y, train, test, pca_components=3)
        changed = y.copy()
        changed[test] = 100 - changed[test]
        other = fit_cca(x, changed, train, test, pca_components=3)
        np.testing.assert_array_equal(fit["model"].x_weights, other["model"].x_weights)
        np.testing.assert_array_equal(fit["model"].y_weights, other["model"].y_weights)
        np.testing.assert_allclose(fit["test_correlations"], -other["test_correlations"], atol=1e-12)
        self.assertGreater(fit["test_correlations"][0], 0.99)
        null = permutation_null(fit, repetitions=20)
        self.assertLess(float(np.abs(null).mean()), 0.3)

    def test_constants_rank_and_invalid_inputs(self):
        x = np.column_stack([np.arange(20), np.ones(20), np.arange(20)])
        projector = FeatureProjector(3).fit(x)
        self.assertEqual(projector.transform(x).shape, (20, 1))
        with self.assertRaises(ValueError):
            FeatureProjector().fit(np.ones((20, 3)))
        with self.assertRaises(ValueError):
            LinearCCA().fit(np.ones((2, 3)), np.ones((2, 3)))
        self.assertTrue(np.isnan(column_correlations(np.ones((5, 1)), np.ones((5, 1)))[0]))


if __name__ == "__main__":
    unittest.main()
