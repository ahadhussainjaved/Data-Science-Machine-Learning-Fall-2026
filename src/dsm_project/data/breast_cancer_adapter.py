"""Load breast cancer measurements with explicit target-label semantics."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_breast_cancer

from dsm_project.config import ProjectConfig
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)


class BreastCancerAdapter:
    """Load scikit-learn's packaged diagnostic dataset without scaling."""

    def load(self, config: ProjectConfig) -> ProjectDataset:
        """Load measurements and define malignant as the positive event.

        Parameters
        ----------
        config
            Configuration defining features, target, and provenance.

        Returns
        -------
        ProjectDataset
            Validated observations with target 1 for malignant and 0
            for benign, plus the original source labels for auditing.

        Raises
        ------
        ValueError
            If source labels, measurements, or configuration are invalid.

        Notes
        -----
        The generated identifier is a row identifier, not a patient ID.
        No preprocessing is fitted and no observations are split here.
        """
        bunch = load_breast_cancer(as_frame=True)

        if tuple(bunch.target_names) != ("malignant", "benign"):
            raise ValueError("Unexpected source class names or ordering")

        frame = bunch.data.copy()
        source_target = np.asarray(bunch.target)

        if frame.empty:
            raise ValueError("Breast cancer dataset contains no observations")
        if source_target.shape != (len(frame),):
            raise ValueError("Source labels must align with observations")
        if not np.isin(source_target, [0, 1]).all():
            raise ValueError("Source labels must be zero or one")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("Features must contain finite, nonmissing values")

        declaration = config.tasks["classification"]
        target_name = str(declaration["target"])
        identifier = str(config.dataset["identifier"])
        features = tuple(config.dataset["feature_columns"])

        if target_name != "is_malignant":
            raise ValueError("The configured target must be is_malignant")
        if declaration.get("positive_event") != "malignant":
            raise ValueError("The positive event must be malignant")
        if not features or len(features) != len(set(features)):
            raise ValueError("Feature names must be nonempty and unique")
        if not set(features).issubset(frame.columns):
            raise ValueError("Configured features are missing from source data")
        if identifier in frame.columns or identifier in {
            target_name,
            "source_target",
        }:
            raise ValueError("Identifier conflicts with an existing column")

        frame.insert(0, identifier, np.arange(1, len(frame) + 1))
        frame["source_target"] = source_target

        # Source: malignant=0, benign=1. Project: malignant=1, benign=0.
        frame[target_name] = (source_target == 0).astype(np.int64)

        task = TaskDefinition(
            name=str(declaration["name"]),
            kind=TaskKind.CLASSIFICATION,
            feature_columns=features,
            target_column=target_name,
            metric=str(declaration["metric"]),
        )

        dataset = ProjectDataset(
            observations=frame,
            identifier=identifier,
            tasks={"classification": task},
            provenance=DatasetProvenance(
                name=str(config.dataset["name"]),
                source=str(config.dataset["source"]),
                license=str(config.dataset["license"]),
                observation_unit=str(config.dataset["observation_unit"]),
            ),
        )
        dataset.validate()
        return dataset