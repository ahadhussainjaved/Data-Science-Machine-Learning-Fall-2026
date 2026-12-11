# Product contract

## Users and decisions

This project serves students and readers learning how machine-learning mathematics becomes reusable, tested code and reproducible applied analysis.

The current investigation asks whether mixture composition and curing age can predict concrete compressive strength for previously unseen recorded mixture compositions.

Results support educational comparison of modeling assumptions and prediction errors. They must not automate construction approval, structural certification, or safety decisions.

Additional investigations will be documented as datasets are selected.

## Dataset suite

### Concrete Compressive Strength

- **Source:** https://doi.org/10.24432/C5PK67
- **License:** CC BY 4.0
- **Observation:** One laboratory strength measurement at a specified curing age.
- **Inputs:** Seven ingredient quantities and curing age.
- **Target:** Concrete compressive strength in MPa.
- **Availability boundary:** Ingredient quantities and requested curing age must be known when predicting; measured strength is excluded from inputs.
- **Sampling and coverage:** Generalization beyond the recorded mixtures, materials, and testing conditions remains uncertain.
- **Documentation:** [Dataset card](DATASET_CARD.md).

## Task-algorithm matrix

Every algorithm explicitly required by the professor must receive a package implementation, tests, and notebook coverage. Pending entries are remaining work, not exclusions.

| Required algorithm | Investigation | Status |
|---|---|---|
| Linear regression | Concrete strength prediction | Implemented; development notebook available; final testing pending |
| Logistic regression | Dataset and classification question pending | Pending |
| Neural network | Dataset and question pending | Pending |
| K-nearest neighbors | Dataset and question pending | Pending |
| Classification tree | Dataset and classification question pending | Pending |
| Regression tree | Dataset and regression question pending | Pending |
| Random forest | Dataset and question pending | Pending |
| Additional ensemble method | Method, dataset, and question pending | Pending |
| PCA | Dataset and representation question pending | Pending |
| K-means | Dataset and structure question pending | Pending |
| DBSCAN | Dataset and density question pending | Pending |

Support vector machines appear in the template guidance but are not in the professor's supplied required list. Their inclusion remains additional scope.

Implementation, notebook, and test links are maintained in the root README.

## Evaluation contract

### Concrete investigation

- Keep identical recorded ingredient compositions in the same partition.
- Use 597 training, 253 validation, and 180 reserved final-test observations.
- Fit preprocessing and model parameters on training observations only.
- Use validation evidence for development and diagnostics.
- Compare against the training-mean baseline and a trusted least-squares implementation.
- Use RMSE in MPa as the primary metric; report MAE and R² as complementary evidence.
- Examine residuals and performance across curing-age ranges.
- Estimate validation RMSE variability by resampling complete mixture groups.
- State that the bootstrap holds predictions fixed and excludes training and model-selection uncertainty.
- Keep final-test scoring reserved until model choices and the evaluation procedure are frozen.

Current evidence supports retaining linear regression as a baseline. No engineering acceptance threshold has been established.

For any later model comparison on this dataset, define the selection rule before fitting new candidates. Do not select or tune models using final-test performance.

## System interfaces

### Implemented investigation path

- Configuration: `configs/concrete.toml`
- Data adapter: `src/dsm_project/data/concrete_adapter.py`
- Grouped partitions: `src/dsm_project/data/splitting.py`
- Student estimator: `src/dsm_project/algorithms/student/linear_regression.py`
- Development evaluation: `src/dsm_project/experiments/concrete.py`
- Uncertainty calculation: `src/dsm_project/evaluation/uncertainty.py`
- Teaching notebook: `notebooks/supervised/01-concrete-linear-regression.ipynb`

Paths above are relative to the repository root.

The download script obtains the public dataset and verifies its checksum. Raw data stay in the ignored `data/local/` folder.

### Remaining integration

The existing example training command, model artifact, API, browser client, and monitoring are template infrastructure. They have not been promoted to serve the concrete student model.

Any future promotion must document model identity, input order and units, validation, limitations, monitoring, and rollback.

## Responsible-use boundary

Predictions are educational estimates, not substitutes for laboratory testing or qualified engineering judgment.

Regression coefficients describe associations rather than causal ingredient effects. Exact composition grouping may miss related batches and nearly identical mixtures.

Report failures and uncertainty alongside aggregate scores. Preserve source attribution and licensing information. Do not commit credentials or private data.