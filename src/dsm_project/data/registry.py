"""Resolve dataset adapters from project configuration."""

from __future__ import annotations

from dsm_project.config import ProjectConfig
from dsm_project.contracts import DatasetAdapter, ProjectDataset
from dsm_project.data.breast_cancer_adapter import BreastCancerAdapter
from dsm_project.data.concrete_adapter import ConcreteExcelAdapter
from dsm_project.data.csv_adapter import CSVProjectAdapter
from dsm_project.data.example import ExampleWineAdapter


def load_project_dataset(config: ProjectConfig) -> ProjectDataset:
    """Load the dataset selected by configuration."""
    adapters: dict[str, DatasetAdapter] = {
        "example_wine": ExampleWineAdapter(),
        "csv": CSVProjectAdapter(),
        "concrete_excel": ConcreteExcelAdapter(),
        "breast_cancer": BreastCancerAdapter(),
    }
    adapter_name = str(config.dataset["adapter"])

    try:
        adapter = adapters[adapter_name]
    except KeyError as error:
        raise ValueError(f"Unknown dataset adapter: {adapter_name}") from error

    return adapter.load(config)