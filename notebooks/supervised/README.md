# Supervised Learning

Supervised learning uses labeled observations to learn a relationship between input features and a target. Regression predicts numerical quantities; classification predicts categories or class probabilities.

Our investigations explain their questions, data, mathematics, implementations, evaluation, failures, and limitations. Reusable algorithms live under `src/dsm_project/algorithms/student/` and are imported by the notebooks.

## Algorithm coverage

| Required algorithm | Investigation | Status |
|---|---|---|
| Linear regression | [Concrete compressive strength](01-concrete-linear-regression.ipynb) | Development evaluation and notebook available; final testing pending |
| Logistic regression | [Breast cancer sample classification](02-breast-cancer-logistic-regression.ipynb) | Development evaluation and notebook available; final testing pending |
| Neural network | To be selected | Pending |
| K-nearest neighbors | To be selected | Pending |
| Classification tree | To be selected | Pending |
| Regression tree | To be selected | Pending |
| Random forest | To be selected | Pending |
| AdaBoost | To be selected | Selected as the additional ensemble; implementation pending |

Support vector machines are optional additional scope and do not replace the ensemble requirement.

## Model and dataset documentation

### Concrete regression

- [Dataset card](../../docs/DATASET_CARD.md)
- [Model card](../../docs/MODEL_CARD.md)
- [Algorithm tests](../../tests/test_student_linear_regression.py)

### Breast cancer classification

- [Dataset card](../../docs/BREAST_CANCER_DATASET_CARD.md)
- [Model card](../../docs/BREAST_CANCER_MODEL_CARD.md)
- [Algorithm tests](../../tests/test