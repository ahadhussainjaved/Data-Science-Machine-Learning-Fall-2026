"""Verify numerical agreement on the original concrete dataset.

Requires the checksum-verified dataset obtained with:
uv run python scripts/download_concrete.py
"""

import numpy as np

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments.concrete import evaluate_concrete_development


def test_concrete_predictions_match_trusted_least_squares() -> None:
    """Check actual validation predictions without scoring final-test rows."""
    config = load_config("configs/concrete.toml")
    dataset = load_project_dataset(config)
    result = evaluate_concrete_development(dataset, config)

    student = result.predictions["student:concrete_linear_regression"]
    reference = result.predictions["reference:linear_regression"]

    student_pipeline = result.models["student:concrete_linear_regression"]
    optimizer = student_pipeline.named_steps["concretelinearregressor"]

    assert optimizer.converged_
    assert student.shape == (len(result.partitions.validation),)

    # Compare predictions directly, rather than rounded aggregate scores.
    np.testing.assert_allclose(
        student,
        reference,
        rtol=0,
        atol=1e-5,
        err_msg="Student predictions differ from trusted least squares",
    )

    # Independently check that the saved objective matches the fitted model.
    training = dataset.observations.iloc[result.partitions.train]
    task = dataset.tasks["regression"]
    training_predictions = student_pipeline.predict(
        training.loc[:, list(task.feature_columns)]
    )
    training_targets = training.loc[:, task.target_column].to_numpy()
    final_objective = 0.5 * np.mean(
        (training_predictions - training_targets) ** 2
    )

    np.testing.assert_allclose(
        optimizer.loss_history_[-1],
        final_objective,
        rtol=1e-12,
        atol=1e-12,
    )