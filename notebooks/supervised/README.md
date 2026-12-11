# Supervised Learning

Supervised learning uses labeled observations to learn a relationship between input features and a target. Regression predicts numerical quantities; classification predicts categories or class probabilities.

Each investigation explains its question, data, mathematics, implementation, evaluation, failures, and limitations. Reusable algorithms live under `src/dsm_project/algorithms/student/` and are imported by the notebooks.

## Algorithm coverage

| Required algorithm | Investigation | Status |
|---|---|---|
| Linear regression | [Concrete compressive strength](01-concrete-linear-regression.ipynb) | Development notebook available; final testing pending |
| Logistic regression | Breast cancer sample classification | Implementation and stratified partitions tested; evaluation and notebook pending |
| Neural network | To be selected | Pending |
| K-nearest neighbors | To be selected | Pending |
| Classification tree | To be selected | Pending |
| Regression tree | To be selected | Pending |
| Random forest | To be selected | Pending |
| AdaBoost | To be selected | Selected as the additional ensemble; implementation pending |

Support vector machines are optional additional scope and do not replace the ensemble requirement.

## Evaluation conventions

- Separate training, validation, and final-test roles.
- Fit preprocessing on training observations only.
- Match partitioning to dependence, class balance, and the investigation.
- Compare student implementations with simple baselines and trusted references.
- Report appropriate metrics, uncertainty, and important failure patterns.
- Keep final-test scoring reserved until development choices are frozen.

## Running the investigations

Follow the [root setup instructions](../../README.md) and each notebook's data-access requirements.

Select the project environment, restart the kernel, and run all cells in order. The concrete investigation requires the checksum-verified dataset obtained with:

`uv run python scripts/download_concrete.py`

Run that command from the repository root.