# Product contract

## Users and decisions

Our project serves readers learning how machine-learning mathematics becomes reusable, tested code and reproducible applied analysis.

We currently investigate concrete-strength regression and breast-cancer sample classification.

Our results support educational comparisons. They must not automate structural certification, clinical diagnosis, or treatment decisions.

## Dataset suite

### Concrete Compressive Strength

- **Source:** https://doi.org/10.24432/C5PK67
- **License:** CC BY 4.0.
- **Observation:** One laboratory strength measurement at a recorded curing age.
- **Inputs:** Seven ingredient quantities and curing age.
- **Target:** Compressive strength in MPa.
- **Availability boundary:** Composition and requested age are known before prediction; measured strength is excluded from inputs.
- **Records:** [Dataset card](DATASET_CARD.md) and [model card](MODEL_CARD.md).

### Breast Cancer Wisconsin Diagnostic

- **Source:** https://doi.org/10.24432/C5DW2B
- **License:** CC BY 4.0.
- **Observation:** One recorded breast mass sample represented by image-derived measurements.
- **Inputs:** Thirty numerical features.
- **Target:** `is_malignant`, with malignant encoded as 1.
- **Availability boundary:** Features require an acquired and processed sample image. Identifiers and both target representations are excluded from inputs.
- **Records:** [Dataset card](BREAST_CANCER_DATASET_CARD.md) and [model card](BREAST_CANCER_MODEL_CARD.md).

Sampling, dependence, and population coverage limit both investigations.

## Required algorithm coverage

Every required algorithm must have a package implementation, tests, and notebook coverage. Pending entries are remaining work, not exclusions.

| Required algorithm | Investigation | Status |
|---|---|---|
| Linear regression | Concrete strength | Development implementation, evaluation, and notebook available; final testing pending |
| Logistic regression | Breast cancer samples | Development implementation, evaluation, and notebook available; final testing pending |
| Neural network | To be selected | Pending |
| K-nearest neighbors | To be selected | Pending |
| Classification tree | To be selected | Pending |
| Regression tree | To be selected | Pending |
| Random forest | To be selected | Pending |
| AdaBoost | To be selected | Selected as the additional ensemble; implementation pending |
| PCA | To be selected | Pending |
| K-means | To be selected | Pending |
| DBSCAN | To be selected | Pending |

Support vector machines are optional additional scope.

We maintain implementation, notebook, and test links in the root README and learning-section READMEs.

## Evaluation contract

### Shared boundaries

- Fit preprocessing and model parameters on training observations only.
- Use validation evidence for development, diagnostics, and documented selection.
- Keep final-test scoring reserved until the procedure is frozen.
- Compare our implementations with simple baselines and matched trusted references.
- Report uncertainty, important errors, and limitations alongside aggregate scores.
- Define selection rules before fitting additional candidates.
- Do not select settings using final-test performance.

### Concrete regression

We group observations by exact matching on seven ingredient quantities.

The partitions contain 597 training, 253 validation, and 180 reserved test observations. No recorded mixture composition overlaps between partitions.

RMSE in MPa is our primary metric. We also report MAE, R², residual patterns, and curing-age diagnostics.

Our grouped bootstrap resamples complete validation mixtures with predictions fixed. It excludes training and model-selection uncertainty.

### Breast cancer classification

We stratify by the malignant indicator using seed 438.

The partitions contain 341 training, 114 validation, and 114 reserved test observations. No row positions overlap, but patient-level independence is not established.

Balanced accuracy is our primary metric. We also report malignant recall, benign recall, precision, confusion counts, ranking metrics, log loss, and Brier score.

Our initial settings are L2 strength 0.01 and threshold 0.5. These are development conventions, not clinically established settings.

Wilson intervals hold the classifier and threshold fixed and assume independent binomial observations. They exclude training, selection, and distribution-shift uncertainty.

## System interfaces

Our reusable data adapters, partitioning, algorithms, evaluation, and uncertainty calculations live under `src/dsm_project/`.

Our investigations use:

| Investigation | Configuration | Notebook |
|---|---|---|
| Concrete regression | `configs/concrete.toml` | `notebooks/supervised/01-concrete-linear-regression.ipynb` |
| Breast cancer classification | `configs/breast_cancer.toml` | `notebooks/supervised/02-breast-cancer-logistic-regression.ipynb` |

Paths above are relative to the repository root.

Our learning sections are organized under `notebooks/supervised/` and `notebooks/unsupervised/`.

The concrete download script verifies the original file's checksum. Raw concrete data remain in the ignored `data/local/` folder. Breast cancer data load from the installed scikit-learn package.

The existing reference training command, API, browser client, and monitoring remain template infrastructure. Neither investigation has been promoted into a released prediction service.

Any promotion must separately document artifact identity, feature order, input validation, limitations, monitoring, and rollback.

## Responsible-use boundary

We preserve dataset attribution and licensing information.

Our coefficients and associations do not establish causal effects. Strong validation scores do not establish safety, clinical suitability, or generalization to unobserved populations.

We report failed predictions and uncertainty. We do not commit credentials or private data.