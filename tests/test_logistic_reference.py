"""Compare student logistic regression with a matched trusted objective."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from dsm_project.algorithms.student.logistic_regression import (
    BatchLogisticClassifier,
)


@pytest.mark.parametrize("l2_strength", [0.01, 0.1])
def test_matches_trusted_regularized_classifier(l2_strength) -> None:
    """Compare probabilities and parameters at two penalty strengths."""
    rng = np.random.default_rng(438)
    features = rng.normal(size=(120, 4))
    true_weights = np.array([0.8, -1.2, 0.4, 0.6])
    scores = features @ true_weights + 0.3
    probabilities = 1 / (1 + np.exp(-scores))
    targets = (rng.random(len(features)) < probabilities).astype(int)

    student = BatchLogisticClassifier(
        learning_rate=0.1,
        max_iterations=20_000,
        tolerance=1e-10,
        l2_strength=l2_strength,
    ).fit(features, targets)

    # Student penalty: l2_strength * ||w||² / 2 added to MEAN loss.
    # Scikit-learn's equivalent strength is C = 1 / (n * l2_strength).
    reference = LogisticRegression(
        C=1 / (len(features) * l2_strength),
        l1_ratio=0,
        solver="newton-cholesky",
        tol=1e-10,
        max_iter=1000,
    ).fit(features, targets)

    assert student.converged_
    np.testing.assert_array_equal(student.classes_, reference.classes_)

    np.testing.assert_allclose(
        student.predict_proba(features),
        reference.predict_proba(features),
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        student.coef_,
        reference.coef_,
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        student.intercept_,
        reference.intercept_,
        rtol=0,
        atol=1e-6,
    )