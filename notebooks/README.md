# Project Investigations

Project notebooks are organized into:

- [Supervised learning](supervised/README.md): regression, classification, neural networks, trees, and ensembles.
- [Unsupervised learning](unsupervised/README.md): PCA, K-means, and DBSCAN.

## Folder structure

```text
notebooks/
├── README.md
├── 00-guided-case-study-template.ipynb
├── supervised/
│   ├── README.md
│   └── 01-concrete-linear-regression.ipynb
└── unsupervised/
    └── README.md
```

## Creating an investigation

Copy the guided template into the appropriate learning folder. Replace all prompts with an original investigation explaining the question, data, mathematics, implementation, verification, results, uncertainty, failures, and conclusions.

Reusable algorithms belong under `src/`. Notebooks import the package implementations.

Each required algorithm must be mapped to its implementation, notebook, and tests. A notebook may compare several methods when they answer one coherent question.

## Paths and execution

Notebooks inside the learning folders use `../../` for Markdown links to files at the repository root.

Configuration loading must support execution from either the repository root or the notebook folder.

Select the project environment, restart the kernel, and run all cells in order. Clear outputs before committing unless submission instructions require rendered outputs.

## Automated checks

Project notebooks are discovered recursively, including nested learning folders.

Run from the repository root:

```powershell
uv run python scripts/download_concrete.py
uv run pytest tests/test_notebooks.py tests/test_repository_contract.py -q
```

## Guidance

- [Assignment](../ASSIGNMENT.md)
- [Notebook case-study standard](../docs/NOTEBOOK_CASE_STUDY_STANDARD.md)
- [Reference examples](../examples/README.md)