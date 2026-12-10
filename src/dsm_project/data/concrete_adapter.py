"""Load and validate the concrete compressive strength dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dsm_project.config import ProjectConfig
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)

COLUMN_NAMES = {
    "Cement (component 1)(kg in a m^3 mixture)": "cement",
    "Blast Furnace Slag (component 2)(kg in a m^3 mixture)": "blast_furnace_slag",
    "Fly Ash (component 3)(kg in a m^3 mixture)": "fly_ash",
    "Water  (component 4)(kg in a m^3 mixture)": "water",
    "Superplasticizer (component 5)(kg in a m^3 mixture)": "superplasticizer",
    "Coarse Aggregate  (component 6)(kg in a m^3 mixture)": "coarse_aggregate",
    "Fine Aggregate (component 7)(kg in a m^3 mixture)": "fine_aggregate",
    "Age (day)": "age",
    "Concrete compressive strength(MPa, megapascals)": "compressive_strength",
}


class ConcreteExcelAdapter:
    """Load concrete measurements without fitting or scaling the data."""

    def load(self, config: ProjectConfig) -> ProjectDataset:
        """Return validated measurements, task definitions, and provenance.

        Parameters
        ----------
        config
            Project configuration containing the local Excel file path.

        Returns
        -------
        ProjectDataset
            Concrete observations with standardized column names.

        Raises
        ------
        FileNotFoundError
            If the configured data file does not exist.
        ValueError
            If columns or measurement values are invalid.
        """
        data_path = config.root / str(config.dataset["path"])
        if not data_path.is_file():
            raise FileNotFoundError(f"Concrete data not found: {data_path}")

        frame = pd.read_excel(data_path, engine="xlrd")
        frame.columns = frame.columns.str.strip()

        if set(frame.columns) != set(COLUMN_NAMES):
            raise ValueError(
                "Concrete dataset columns do not match the expected schema"
            )

        frame = frame.rename(columns=COLUMN_NAMES)
        frame = frame.apply(pd.to_numeric, errors="raise")

        if frame.empty:
            raise ValueError("Concrete dataset contains no observations")
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError("Concrete measurements must be finite and nonmissing")
        if (frame < 0).any().any():
            raise ValueError("Concrete measurements must not be negative")
        if (frame["age"] <= 0).any():
            raise ValueError("Concrete curing age must be positive")

        # Preserve original rows, including duplicates, for later investigation.
        frame.insert(0, "observation_id", np.arange(1, len(frame) + 1))

        declaration = config.tasks["regression"]
        task = TaskDefinition(
            name=str(declaration["name"]),
            kind=TaskKind.REGRESSION,
            feature_columns=tuple(config.dataset["feature_columns"]),
            target_column=str(declaration["target"]),
            metric=str(declaration["metric"]),
        )
        dataset = ProjectDataset(
            observations=frame,
            identifier=str(config.dataset["identifier"]),
            tasks={"regression": task},
            provenance=DatasetProvenance(
                name=str(config.dataset["name"]),
                source=str(config.dataset["source"]),
                license=str(config.dataset["license"]),
                observation_unit=str(config.dataset["observation_unit"]),
            ),
        )
        dataset.validate()
        return dataset