# Model card: Concrete linear regression

## Model identity

- **Estimator:** `ConcreteLinearRegressor`
- **Registry name:** `concrete_linear_regression`
- **Implementation:** `src/dsm_project/algorithms/student/linear_regression.py`
- **Configuration:** `configs/concrete.toml`
- **Status:** Development baseline; not deployed.
- **Artifact version:** No concrete model artifact has been released.
- **Source revision:** To be recorded when the final evaluation procedure is frozen.
- **Training-data identity:** UCI Concrete Compressive Strength; file checksum recorded in `DATASET_CARD.md`.

Paths above are relative to the repository root.

## Intended use

Investigate prediction of concrete compressive strength in MPa for previously unseen recorded mixture compositions at specified curing ages.

Inputs are seven ingredient quantities in kg/m³ and age in days.

The model must not certify structural safety, approve concrete mixtures, or replace laboratory testing and qualified engineering judgment.

## Training and development

The model minimizes half the mean squared error using full-batch gradient descent without regularization.

- Initialize weights and intercept at zero.
- Standardize inputs using training means and standard deviations.
- Keep the target in MPa.
- Learning rate: 0.05.
- Maximum updates: 20,000.
- Gradient-norm tolerance: 1e-8.
- Group observations by exact matching on the seven ingredient quantities.
- Split seed: 438.
- Training: 597 observations from 256 groups.
- Validation: 253 observations from 86 groups.
- Reserved final test: 180 observations from 86 groups.

No recorded mixture composition overlaps between partitions.

Comparisons use a training-mean baseline and scikit-learn's unregularized least-squares estimator. Our model converged after 13,311 updates.

## Validation evidence

| Model | RMSE (MPa) | MAE (MPa) | R² |
|---|---:|---:|---:|
| Training-mean baseline | 18.359 | 14.485 | −0.021 |
| Our linear regression | 11.197 | 8.964 | 0.620 |
| Trusted linear regression | 11.197 | 8.964 | 0.620 |

Our metrics and the reference metrics agree to the displayed precision.

The 95% grouped bootstrap RMSE interval is 9.621–12.663 MPa, using 2,000 resamples and seed 438. Predictions remain fixed; the interval excludes training and model-selection uncertainty.

The final test set has not been scored.

## Failure analysis

The largest absolute validation error was 29.688 MPa.

For observations aged 1–7 days, mean residual was −10.289 MPa, indicating average overprediction. For ages 29–90 days, mean residual was 9.050 MPa, indicating average underprediction.

These opposing errors show why a small overall mean residual does not imply consistently accurate predictions.

## Limitations

- Additive linear effects may inadequately represent age relationships and ingredient interactions.
- Exact composition grouping may miss related batches and near-identical mixtures.
- Correlated ingredients can make coefficients unstable.
- Coverage of new materials, curing environments, and testing procedures is uncertain.
- Negative predictions are possible even though none occurred in this validation sample.
- Predictions outside observed input ranges may be unreliable.
- Coefficients do not establish causal effects.

## Promotion and monitoring status

Retain the model as an educational baseline. It has not been promoted to the prediction API.

Before any deployment, define supported inputs, error-handling behavior, model identity, monitoring, and rollback. Final evaluation and a documented promotion decision remain pending.
## Additional numerical verification

On the concrete validation partition, the largest absolute difference between
our predictions and trusted least-squares predictions was approximately
3.054 × 10⁻⁷ MPa.

An automated integration test now requires prediction agreement within
10⁻⁵ MPa, confirms optimizer convergence, and independently checks that the
recorded final training objective matches the fitted model's training error.

Test: [Concrete numerical verification](../tests/test_concrete_verification.py).

This supports implementation correctness for this experiment. It does not
remove the model's predictive limitations or establish clinical, engineering,
or safety suitability. Final-test performance remains unevaluated.