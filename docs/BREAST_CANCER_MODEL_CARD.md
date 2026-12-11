# Model card: Breast cancer logistic regression

## Model identity

- **Estimator:** `BatchLogisticClassifier`.
- **Registry name:** `logistic_regression`.
- **Implementation:** `src/dsm_project/algorithms/student/logistic_regression.py`.
- **Configuration:** `configs/breast_cancer.toml`.
- **Notebook:** `notebooks/supervised/02-breast-cancer-logistic-regression.ipynb`.
- **Status:** Educational development baseline; not deployed.
- **Artifact version:** No breast-cancer model artifact has been released.
- **Source revision:** To be recorded when the final evaluation procedure is frozen.

Paths above are relative to the repository root.

## Data and intended use

We use the Breast Cancer Wisconsin Diagnostic dataset supplied with scikit-learn.

- **Original dataset:** https://doi.org/10.24432/C5DW2B
- **License:** CC BY 4.0.
- **Dataset documentation:** [Dataset card](BREAST_CANCER_DATASET_CARD.md).
- **Observation:** One recorded breast mass sample represented by image-derived measurements.
- **Inputs:** Thirty numerical features.
- **Target:** `is_malignant`, with malignant encoded as 1 and benign as 0.

Our investigation compares classification methods. It must not be used to diagnose patients or make treatment decisions.

## Training and evaluation design

We use stratified partitions with random seed 438:

| Partition | Observations | Purpose |
|---|---:|---|
| Training | 341 | Fit preprocessing and parameters |
| Validation | 114 | Compare models and examine failures |
| Final test | 114 | Reserved for the frozen procedure |

We fit feature standardization on training observations only. Identifiers and both target representations are excluded from model inputs.

Row positions do not overlap between partitions. Patient-level independence has not been established.

## Mathematical objective and settings

Our classifier minimizes mean binary log loss plus:

`l2_strength * ||weights||² / 2`

The intercept is not penalized.

- Learning rate: 0.1.
- Maximum updates: 20,000.
- Gradient-norm tolerance: 1e-7.
- L2 strength: 0.01.
- Initialization: Zero weights and intercept.
- Classification threshold: 0.5.
- Completed updates: 9,352.
- Convergence tolerance reached: Yes.

These are declared development settings, not evidence that optimal settings have been found.

Our trusted comparison uses the same objective, with scikit-learn regularization parameter `C = 1 / (n_training * l2_strength)`.

## Validation results

| Metric | Training-prior baseline | Our logistic regression |
|---|---:|---:|
| Balanced accuracy | 0.5000 | 0.9535 |
| Accuracy | 0.6228 | 0.9649 |
| Malignant recall | 0.0000 | 0.9070 |
| Benign recall | 1.0000 | 1.0000 |
| Malignant precision | 0.0000 | 1.0000 |
| ROC AUC | 0.5000 | 0.9938 |
| Average precision | 0.3772 | 0.9913 |
| Log loss | 0.6627 | 0.1037 |
| Brier score | 0.2349 | 0.0310 |

The baseline makes no malignant predictions; its precision is displayed as zero by convention.

Our probabilities differed from the matched trusted classifier by at most approximately 0.000003684 on validation observations.

Final-test performance has not been evaluated.

## Errors and uncertainty

At threshold 0.5, our model produced:

- True positives: 39.
- False negatives: 4.
- True negatives: 71.
- False positives: 0.

The four missed malignant samples received malignant probabilities between approximately 0.093 and 0.372.

Approximate individual 95% Wilson intervals are:

| Metric | Estimate | Interval |
|---|---:|---:|
| Malignant recall | 0.9070 | 0.7840–0.9632 |
| Benign recall | 1.0000 | 0.9487–1.0000 |
| Malignant precision | 1.0000 | 0.9103–1.0000 |

These intervals assume independent binomial observations and hold the classifier and threshold fixed. They exclude training, model-selection, and distribution-shift uncertainty. They are not simultaneous intervals or intervals for individual predicted probabilities.

## Probability reliability

Intermediate probability bins contain few observations. The reliability diagnostic does not establish that our model is well calibrated.

High ROC AUC and perfect observed precision do not eliminate important individual errors.

## Verification

Our tests cover analytic examples, finite-difference gradients, numerical stability, invalid inputs, determinism, probability contracts, and matched trusted-library comparisons.

Evaluation tests check training-only preprocessing, malignant-positive error semantics, and independence from changes to reserved test features.

## Decision and remaining work

We retain our model as an educational baseline.

Before final evaluation, we will freeze preprocessing, model settings, thresholds, and the evaluation procedure.

Our model has not been promoted to the API. Any future deployment would require a separate documented decision, artifact identity, supported-input contract, monitoring, and rollback procedure.