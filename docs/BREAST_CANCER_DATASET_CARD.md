# Dataset card: Breast Cancer Wisconsin Diagnostic

## Investigation

How well can logistic regression distinguish malignant from benign recorded samples using numerical image features?

This is an educational classification investigation, not a clinical diagnostic tool.

## Source and access

- **Original repository:** UCI Machine Learning Repository.
- **Dataset DOI:** https://doi.org/10.24432/C5DW2B
- **Creators:** William H. Wolberg, W. Nick Street, and Olvi L. Mangasarian.
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Loader:** `sklearn.datasets.load_breast_cancer`.
- **Installed scikit-learn version:** 1.9.1.
- **Software environment:** Dependencies are recorded in `pyproject.toml` and `uv.lock`.
- **Access:** Loaded from the installed package without a separate download or credentials.
- **Loader documentation:** https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html

Credit the dataset creators and link to the original dataset. The dataset license is separate from the software package license.

## Observation and measurements

Features were computed from digitized images of fine-needle aspirates of breast masses. They describe cell nuclei in each image.

One row represents one recorded sample, not one individual nucleus.

| Measurement | Meaning |
|---|---|
| Radius | Mean distance from the center to perimeter points |
| Texture | Standard deviation of grayscale values |
| Perimeter | Nucleus boundary length |
| Area | Nucleus area |
| Smoothness | Local variation in radius lengths |
| Compactness | A shape measure derived from perimeter and area |
| Concavity | Severity of concave portions of the contour |
| Concave points | Number of concave portions of the contour |
| Symmetry | A measure of shape symmetry |
| Fractal dimension | A measure of boundary complexity |

Each measurement has mean, standard-error, and "worst" summaries. The supplied description defines "worst" as the mean of the three largest values. Together these produce 30 numerical features.

The supplied description does not fully establish physical units for every column. We do not invent units.

## Verified initial inspection

- Observations: 569.
- Numerical input features: 30.
- Malignant observations: 212.
- Benign observations: 357.
- Missing feature values: 0.
- Nonfinite feature values: 0.
- Duplicate feature rows: 0.

## Labels and leakage boundary

The source labels are `0` for malignant and `1` for benign.

The project target, `is_malignant`, uses:

- `1`: malignant, the positive event.
- `0`: benign, the negative event.

The adapter preserves original labels in `source_target` and tests the conversion against every source observation.

Neither target representation nor the generated observation identifier is included in the 30 model inputs.

The adapter preserves unscaled measurements. It does not fit preprocessing or create partitions.

## Evaluation plan

Fit preprocessing on training observations only. Use validation evidence for development and reserve final-test scoring until the procedure is frozen.

Assess class-specific errors and predicted probabilities alongside aggregate performance. In particular, report malignant recall and false negatives explicitly.

We have implemented and tested partitioning and development evaluation. Our teaching notebook includes validation results, uncertainty, and failure analysis. Final-test evaluation remains reserved.

## Implemented stratified partitions

The split uses random seed 438 and stratifies by `is_malignant`.

| Partition | Observations | Purpose |
|---|---:|---|
| Training | 341 | Fit preprocessing and model parameters |
| Validation | 114 | Develop and compare models |
| Final test | 114 | Evaluate the frozen procedure later |

Every observation appears in exactly one partition. No row positions overlap, and class proportions are approximately preserved.

Validation and test fractions each represent 20% of the full dataset. Integer rounding determines the final partition sizes.

The splitter does not fit preprocessing or a model. It uses labels only to stratify the partitions.

This is row-level stratification, not patient-group separation. Original patient identifiers are unavailable in the packaged feature table.

## Limitations and responsible use

Class counts are unequal. Accuracy alone may conceal important errors.

A generated row identifier supports traceability but does not establish patient-level independence.

The absence of duplicate feature rows does not prove independence. Sampling and population coverage limit generalization claims.

The inputs require an acquired and processed sample image. This investigation does not predict cancer from ordinary demographic information.

Results must not be used to diagnose patients or make treatment decisions.

## Verification

Data tests check dataset size, feature boundaries, original measurements, label conversion, and rejection of invalid configuration.

Split tests verify coverage, partition sizes, class proportions, reproducibility, and rejection of invalid settings and labels.

Paths relative to the repository root:

- Data adapter: `src/dsm_project/data/breast_cancer_adapter.py`.
- Data tests: `tests/test_breast_cancer_data.py`.
- Split implementation: `src/dsm_project/data/stratified_splitting.py`.
- Split tests: `tests/test_stratified_splitting.py`.

## Related investigation records

- [Teaching notebook](../notebooks/supervised/02-breast-cancer-logistic-regression.ipynb)
- [Model card](BREAST_CANCER_MODEL_CARD.md)
- [Evaluation tests](../tests/test_breast_cancer_experiments.py)
