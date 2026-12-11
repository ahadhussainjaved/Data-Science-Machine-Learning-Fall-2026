# Data Science and Machine Learning

We connect machine-learning mathematics with reusable implementations, correctness tests, and reproducible applied investigations.

Our project extends the supplied CMOR 438 / INDE 577 repository scaffold. We retain its package, reference examples, testing, CI, and service infrastructure while developing our own algorithm implementations and teaching notebooks.

Our current investigations cover concrete-strength regression and breast-cancer sample classification. The remaining required algorithms are tracked explicitly below.

## Project goals

We aim to:

- Implement the important algorithmic behavior directly under `src/`.
- Explain mathematical objectives and connect them to working code.
- Verify correctness using analytic examples and matched trusted references.
- Investigate real questions using documented datasets.
- Respect training, validation, and final-test boundaries.
- Interpret uncertainty, failures, and limitations alongside aggregate scores.
- Maintain a reproducible repository with meaningful Git history and passing CI.

Our investigations are educational. Their results do not establish suitability for structural certification, clinical diagnosis, or treatment decisions.

## Current investigations

| Investigation | Question | Notebook |
|---|---|---|
| Concrete compressive strength | How well can linear regression predict strength for previously unseen recorded mixture compositions at specified curing ages? | [Concrete regression](notebooks/supervised/01-concrete-linear-regression.ipynb) |
| Breast cancer sample classification | How well can logistic regression distinguish malignant from benign recorded samples using numerical image features? | [Breast cancer classification](notebooks/supervised/02-breast-cancer-logistic-regression.ipynb) |

## Algorithm coverage

Every required algorithm must have a reusable package implementation, meaningful tests, and clearly mapped notebook coverage.

### Supervised learning

| Algorithm | Implementation | Notebook | Tests | Status |
|---|---|---|---|---|
| Linear regression | [Our regressor](src/dsm_project/algorithms/student/linear_regression.py) | [Concrete investigation](notebooks/supervised/01-concrete-linear-regression.ipynb) | [Correctness](tests/test_student_linear_regression.py), [real-data comparison](tests/test_concrete_verification.py) | Development available; final evaluation pending |
| Logistic regression | [Our classifier](src/dsm_project/algorithms/student/logistic_regression.py) | [Breast cancer investigation](notebooks/supervised/02-breast-cancer-logistic-regression.ipynb) | [Correctness](tests/test_student_logistic_regression.py), [matched reference](tests/test_logistic_reference.py) | Development available; final evaluation pending |
| Neural network | Pending | Pending | Pending | Not yet implemented |
| K-nearest neighbors | Pending | Pending | Pending | Not yet implemented |
| Classification tree | Pending | Pending | Pending | Not yet implemented |
| Regression tree | Pending | Pending | Pending | Not yet implemented |
| Random forest | Pending | Pending | Pending | Not yet implemented |
| AdaBoost | Pending | Pending | Pending | Selected as the additional ensemble method |

### Unsupervised learning

| Algorithm | Purpose | Implementation and notebook status |
|---|---|---|
| PCA | Representation, compression, and variance analysis | Pending |
| K-means | Partitioning by minimizing within-cluster squared distances | Pending |
| DBSCAN | Density-connected groups and noise identification | Pending |

Support vector machines are optional additional scope and do not replace the additional ensemble requirement.

Browse our [supervised](notebooks/supervised/README.md) and [unsupervised](notebooks/unsupervised/README.md) learning sections.

## Installation and environment

Install:

- [Git](https://git-scm.com/)
- [uv](https://docs.astral.sh/uv/)
- [VS Code](https://code.visualstudio.com/) with Python and Jupyter extensions

Docker is optional for exercising the existing containerized reference service.

Clone this repository:

```powershell
git clone https://github.com/ahadhussainjaved/Data-Science-Machine-Learning-Fall-2026.git
cd Data-Science-Machine-Learning-Fall-2026
```

Run all subsequent commands from the repository root unless stated otherwise.

Prepare the locked environment and notebook kernel:

```powershell
uv sync --locked
uv run python scripts/setup_project.py
```

The repository selects Python through `.python-version`. Dependencies are declared in `pyproject.toml` and resolved in `uv.lock`.

`uv run` uses the project environment; manual activation is not required.

Open the complete repository folder in VS Code. Select the project’s `.venv` Python environment or the **DSM Project** kernel when running notebooks.

## Data access and provenance

### Concrete Compressive Strength

- **Original source:** https://doi.org/10.24432/C5PK67
- **License:** CC BY 4.0
- **Documentation:** [Concrete dataset card](docs/DATASET_CARD.md)

Obtain the dataset:

```powershell
uv run python scripts/download_concrete.py
```

The script downloads the public UCI archive and verifies the Excel file against the documented SHA-256 checksum.

The resulting file is stored at:

```text
data/local/Concrete_Data.xls
```

An existing file is verified before reuse. A checksum mismatch raises an error.

### Breast Cancer Wisconsin Diagnostic

- **Original source:** https://doi.org/10.24432/C5DW2B
- **License:** CC BY 4.0
- **Documentation:** [Breast cancer dataset card](docs/BREAST_CANCER_DATASET_CARD.md)

Our adapter loads the dataset included with scikit-learn. No separate download or credentials are required.

The source uses malignant = 0 and benign = 1. Our adapter explicitly creates `is_malignant`, with malignant = 1 and benign = 0.

Identifiers and both target representations are excluded from model inputs.

### Data-handling conventions

Keep downloaded raw data in the ignored `data/local/` directory. Do not commit credentials, private records, restricted data, or `.env` files.

Unit tests use constructed records or packaged data where appropriate. Concrete integration and notebook tests require the verified original concrete file.

See [data handling](data/README.md) and [security guidance](SECURITY.md). Dataset licenses are documented separately from the repository’s [software license](LICENSE).

## Running our notebooks

1. Open a notebook under `notebooks/supervised/`.
2. Select the project environment.
3. Restart the kernel.
4. Run all cells in order.

Configuration loading supports execution from the repository root or the nested notebook folder.

Download the concrete dataset before running its notebook. The breast cancer notebook uses its packaged dataset directly.

Our notebook narrative follows this sequence:

1. Investigation question and intended use.
2. Provenance, features, targets, and limitations.
3. Purposeful exploration.
4. Evaluation boundaries and baseline.
5. Mathematical model.
6. Our implementation and verification.
7. Results and uncertainty.
8. Failure analysis.
9. Conclusions and next experiments.

Reusable estimators and evaluation behavior belong in the package. Notebooks orchestrate, visualize, and explain that behavior.

Clear outputs before committing unless submission instructions require rendered outputs.

## Our concrete regression investigation

### Method

Our affine linear model minimizes half the mean squared error using batch gradient descent.

We compare it with:

- A training-mean baseline.
- Scikit-learn’s unregularized least-squares estimator.

### Evaluation boundary

We group observations by exact matching on seven ingredient quantities. All observations with the same recorded composition stay in one partition.

| Partition | Observations | Mixture groups |
|---|---:|---:|
| Training | 597 | 256 |
| Validation | 253 | 86 |
| Reserved final test | 180 | 86 |

We fit standardization using training observations only.

### Development findings

| Model | Validation RMSE (MPa) | Validation MAE (MPa) | Validation R² |
|---|---:|---:|---:|
| Training-mean baseline | 18.359 | 14.485 | −0.021 |
| Our linear regression | 11.197 | 8.964 | 0.620 |
| Trusted least-squares reference | 11.197 | 8.964 | 0.620 |

Our largest absolute validation prediction difference from the trusted solver was approximately **0.000000305 MPa**.

The 95% grouped bootstrap validation RMSE interval was **9.621–12.663 MPa**. Predictions remain fixed during resampling; training and model-selection uncertainty are excluded.

The largest absolute validation error was **29.688 MPa**. Age-based diagnostics revealed systematic errors.

Exact composition grouping may miss related batches and nearly identical mixtures. Our results do not support structural certification.

### Records

- [Notebook](notebooks/supervised/01-concrete-linear-regression.ipynb)
- [Configuration](configs/concrete.toml)
- [Dataset card](docs/DATASET_CARD.md)
- [Model card](docs/MODEL_CARD.md)
- [Development evaluation](src/dsm_project/experiments/concrete.py)
- [Evaluation tests](tests/test_concrete_experiments.py)

## Our breast cancer classification investigation

### Method

Our binary logistic classifier minimizes mean log loss with an explicit L2 weight penalty. The intercept is not penalized.

We compare it with:

- A baseline using training class proportions.
- Scikit-learn logistic regression with matching regularization.

The initial L2 strength is **0.01**, and the classification threshold is **0.5**. These are development settings, not clinically established choices.

### Evaluation boundary

We use stratified partitions with seed 438:

| Partition | Observations | Purpose |
|---|---:|---|
| Training | 341 | Fit preprocessing and parameters |
| Validation | 114 | Develop comparisons and inspect failures |
| Reserved final test | 114 | Evaluate the frozen procedure later |

No row positions overlap. Patient-level independence has not been established.

### Development findings

| Metric | Training-prior baseline | Our logistic regression |
|---|---:|---:|
| Balanced accuracy | 0.5000 | 0.9535 |
| Accuracy | 0.6228 | 0.9649 |
| Malignant recall | 0.0000 | 0.9070 |
| Benign recall | 1.0000 | 1.0000 |
| ROC AUC | 0.5000 | 0.9938 |
| Average precision | 0.3772 | 0.9913 |
| Log loss | 0.6627 | 0.1037 |
| Brier score | 0.2349 | 0.0310 |

Our model identified **39 of 43 malignant validation samples**, missing four. It correctly classified all **71 benign validation samples**.

Our largest absolute validation probability difference from the matched trusted classifier was approximately **0.000003684**.

The approximate individual 95% Wilson interval for malignant recall was **0.7840–0.9632**. Its binomial interpretation assumes independent observations and excludes training and model-selection uncertainty.

Probability diagnostics contain sparse intermediate bins. High ROC AUC and perfect observed precision do not establish clinical suitability or reliable individual probabilities.

### Records

- [Notebook](notebooks/supervised/02-breast-cancer-logistic-regression.ipynb)
- [Configuration](configs/breast_cancer.toml)
- [Dataset card](docs/BREAST_CANCER_DATASET_CARD.md)
- [Model card](docs/BREAST_CANCER_MODEL_CARD.md)
- [Development evaluation](src/dsm_project/experiments/breast_cancer.py)
- [Evaluation tests](tests/test_breast_cancer_experiments.py)

## Package implementation conventions

Our implementations use:

- Typed, documented public interfaces.
- NumPy-style docstrings.
- Explicit fitted attributes.
- Input validation and useful exceptions.
- Deterministic behavior or controlled randomness.
- Mathematical objectives consistent with the code.
- Analytic, numerical, and trusted-reference comparisons.

The registry exposes algorithms through `create_student_algorithm`.

Existing technical names such as `algorithms/student/`, `STUDENT_ALGORITHMS`, and `student:` result identifiers remain stable. Our explanatory writing uses “we” and “our.”

The supplied `BatchLinearRegressor` remains a reference exemplar. Our concrete investigation imports `ConcreteLinearRegressor`; our classification investigation imports `BatchLogisticClassifier`.

Using scikit-learn interfaces and pipelines supports interoperability. Calling a library estimator alone does not satisfy our algorithm-implementation requirements.

## Tests and verification

Prepare the data and run the complete checks:

```powershell
uv run python scripts/setup_project.py
uv run python scripts/download_concrete.py
uv run ruff check src tests scripts
uv run pytest -q
uv build
```

Our tests cover:

- Hand-computable examples and numerical gradients.
- Trusted-reference agreement.
- Invalid inputs and unfitted models.
- Output shapes and probability contracts.
- Deterministic fitting and splitting.
- Training-only preprocessing.
- Target exclusion and class semantics.
- Group separation and stratification.
- Uncertainty calculations.
- Notebook structure and clean-kernel execution.
- Existing artifact and API contracts.

Student-project notebooks are discovered recursively, including the supervised and unsupervised folders.

## Continuous integration

The quality workflow runs on pull requests and pushes to `main`.

It:

1. Reproduces the locked environment.
2. Prepares the package and notebook kernel.
3. Runs Ruff.
4. Downloads and verifies concrete data.
5. Builds the package.
6. Executes tests and notebooks.
7. Exercises the supplied reference smoke path.

Separate workflows provide container checks and tagged releases.

Passing CI verifies the implemented checks; it does not imply that all required algorithms or project deliverables are complete.

## Supplied reference infrastructure

The original scaffold includes:

```text
configuration
    -> validated data adapter
    -> declared learning task
    -> reference experiment
    -> saved model artifact
    -> prediction API and browser client
    -> structured logging, tests, container, and CI
```

We retain this infrastructure separately from our applied investigations.

To exercise the supplied wine-data reference path:

```powershell
uv run dsm-project verify
uv run dsm-project train-example
uv run dsm-project serve
```

While the server runs, open `http://127.0.0.1:8000`.

Available interfaces include:

- `GET /health`
- `GET /model`
- `POST /predict`
- `GET /docs`

Stop the server with **Ctrl + C**.

When Docker is available:

```powershell
docker compose up --build
```

These commands exercise the supplied reference service. They do not train or deploy our concrete or breast cancer implementations.

Neither investigation has been promoted into a released prediction service. Any promotion requires a separately documented artifact identity, validation contract, monitoring, and rollback procedure.

## Repository map

| Location | Responsibility |
|---|---|
| `configs/` | Dataset and experiment declarations |
| `data/local/` | Ignored local raw files |
| `data/fixtures/` | Location reserved for small CI-safe records |
| `examples/` | Supplied reference demonstrations |
| `notebooks/supervised/` | Our supervised investigations |
| `notebooks/unsupervised/` | Our unsupervised investigations |
| `src/dsm_project/data/` | Adapters, validation, and partitioning |
| `src/dsm_project/algorithms/student/` | Our algorithm implementations |
| `src/dsm_project/algorithms/registry.py` | Explicit algorithm registration |
| `src/dsm_project/experiments/` | Repeatable development evaluation |
| `src/dsm_project/evaluation/` | Evaluation and uncertainty calculations |
| `src/dsm_project/artifacts/` | Existing model persistence contracts |
| `src/dsm_project/service/` | Existing API and browser client |
| `src/dsm_project/monitoring/` | Existing structured logging |
| `scripts/` | Setup, data download, and system utilities |
| `tests/` | Mathematical, contract, integration, and notebook checks |
| `docs/` | Dataset, model, scope, ownership, and operations records |
| `.github/` | Pull-request guidance and automated workflows |

## Development and review workflow

We use branches and pull requests for coherent changes.

Start from an updated `main`:

```powershell
git switch main
git pull --ff-only
git switch -c project/short-purpose
```

Define the task and verification plan, implement the change, and run focused tests.

Before review:

```powershell
uv run ruff check src tests scripts
uv run pytest -q
uv build
git diff --check
git status
```

Stage only intended files. Include verification evidence and limitations in the pull request.

Complete review or documented self-review and merge after checks pass. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Final evaluation and remaining work

Neither investigation’s reserved final test set has been scored.

Before final evaluation, we will freeze preprocessing, model selection, settings, thresholds, and the evaluation procedure. We will report final-test findings separately from development evidence.

Remaining work includes:

- Implementing the remaining required algorithms.
- Adding their applied notebooks and correctness tests.
- Maintaining the complete algorithm-to-notebook mapping.
- Completing frozen-procedure final evaluations.
- Updating ownership and engineering decision records.
- Completing any artifact, operations, or release work required by the final scope.
- Auditing the repository against the professor’s rubric.

## Documentation

- [Product contract](docs/PRODUCT_CONTRACT.md)
- [Notebook guide](notebooks/README.md)
- [Notebook case-study standard](docs/NOTEBOOK_CASE_STUDY_STANDARD.md)
- [Implementation guidance](STUDENT_IMPLEMENTATION_GUIDE.md)
- [Assignment guidance](ASSIGNMENT.md)
- [Project checklist](PROJECT_CHECKLIST.md)
- [Milestones](MILESTONES.md)
- [Team ownership](docs/TEAM_OWNERSHIP.md)
- [Operations](docs/OPERATIONS.md)
- [Data handling](data/README.md)
- [Security policy](SECURITY.md)
- [Software license](LICENSE)

Some inherited guidance and planning records remain to be reconciled with our final project scope.

## Troubleshooting

Run commands from the repository root and use the project environment.

For notebook import failures, rerun:

```powershell
uv sync --locked
uv run python scripts/setup_project.py
```

For missing concrete data, run:

```powershell
uv run python scripts/download_concrete.py
```

When reporting a failure, include the command, complete error, operating system, and these environment details:

```powershell
uv --version
uv run python --version
uv run python -c "import sys; print(sys.executable)"
```

Do not resolve project environment problems by installing unrelated packages globally.