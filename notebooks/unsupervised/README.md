# Unsupervised Learning

Unsupervised learning investigates structure in data without using target labels to fit the method.

Reusable algorithms belong under `src/dsm_project/algorithms/student/`. Notebooks import those implementations and explain their mathematics, evaluation, and limitations.

## Required algorithms

| Algorithm | Purpose | Status |
|---|---|---|
| PCA | Find orthogonal directions of variation for representation or compression | Pending |
| K-means | Partition observations by minimizing within-cluster squared distances | Pending |
| DBSCAN | Identify density-connected groups and mark noise observations | Pending |

Notebook links will be added when the investigations are completed.

## Evaluation conventions

- Define what useful structure means for the investigation.
- Explain scaling, distance, and feature choices.
- Keep outcome labels out of unsupervised fitting.
- Distinguish external label-based evaluation from label-free evidence.
- Assess stability, reconstruction, geometry, or density as appropriate.
- Compare implementations with hand-computable cases and trusted references.
- Do not interpret clusters or projections as proof of causation.

When PCA feeds a supervised model, fit it within the training boundary. For descriptive analysis using the complete analysis dataset, state that scope explicitly.

## Running investigations

Follow the [root setup instructions](../../README.md) and each notebook's data-access requirements.

Select the project environment, restart the kernel, and run all cells in order.

## Interpretation limits

A visually appealing projection or high clustering score does not establish scientific usefulness. Conclusions must consider sampling, sensitivity, domain meaning, and failure cases.