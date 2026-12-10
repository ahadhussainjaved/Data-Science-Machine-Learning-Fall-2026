# Dataset card

## Identity and provenance

- **Dataset name:** Concrete Compressive Strength
- **Source owner:** I-Cheng Yeh; hosted by the UCI Machine Learning Repository
- **Source URL:** https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- **Retrieval method:** Downloaded the ZIP archive from UCI and extracted the original files.
- **Retrieval date:** December 10, 2026
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Dataset DOI:** https://doi.org/10.24432/C5PK67
- **Local data file:** `data/local/Concrete_Data.xls`
- **Supporting documentation:** `data/local/Concrete_Readme.txt`
- **File checksum (SHA-256):** 710076C66B9CA3F8050E7942F3DCBDBE04013534DAEB0077FFD3079A52D8E0C4
### Citation

Yeh, I. (1998). Concrete Compressive Strength [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67.

## Observation and sampling

One row represents a concrete mixture tested at a recorded curing age.

The dataset contains 1,030 observations, eight input features, and one target: concrete compressive strength in MPa.

Some observations may represent similar mixtures tested at different ages. We will check for repeated mixtures before choosing how to split the data.

The sampling process and population coverage will be reviewed using the dataset documentation.

## Schema and measurement

The dataset has eight input features and one target.

| Variable | Role | Unit |
|---|---|---|
| Cement | Input | kg/m³ |
| Blast furnace slag | Input | kg/m³ |
| Fly ash | Input | kg/m³ |
| Water | Input | kg/m³ |
| Superplasticizer | Input | kg/m³ |
| Coarse aggregate | Input | kg/m³ |
| Fine aggregate | Input | kg/m³ |
| Age | Input | Days |
| Concrete compressive strength | Target | MPa |

The model will estimate strength from mixture composition and a specified curing age. Measured compressive strength must never be included among the inputs.

We will verify column names, missing values, and measurement ranges when loading the file.

## Data access and privacy

Download the dataset from:
https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength

Extract Concrete_Data.xls and Concrete_Readme.txt into data/local/.

The data/local/ folder is ignored by Git. The original files remain local.

The dataset is publicly available under CC BY 4.0. No credentials are required.

A small constructed test fixture will be added under data/fixtures/ so automated tests can run without the local dataset.

## Representativeness and limitations

The dataset may not represent all concrete mixtures, materials, curing conditions, or testing procedures.

Concrete strength can depend nonlinearly on composition and age. Linear regression will serve as an interpretable baseline.

We will check for duplicate records and repeated mixtures before splitting the data to reduce the risk of overly optimistic evaluation.

Predictions outside the observed feature ranges may be unreliable.

This project is an educational investigation. Its predictions must not be used to certify concrete strength or structural safety.

## Initial file inspection

- Observations: 1,030
- Columns: 9 — eight inputs and one target
- Missing values: None detected
- Exact duplicate rows: 25

Duplicate rows have not been removed. We will investigate repeated records and mixture compositions before splitting the data to prevent overlap between training and evaluation sets.

## Repeated mixtures and evaluation boundary

The seven ingredient columns identify 428 distinct recorded mixture compositions. Of these, 182 appear more than once, covering 784 rows. One composition appears in 20 rows.

Our question is how well linear regression predicts strength for previously unseen mixture compositions at specified curing ages.

We will group observations by their seven ingredient values. All rows with the same recorded composition must remain in the same partition.

We will reserve separate training, validation, and final-test groups. Preprocessing will be fitted on training data only. Validation data will guide model choices; final-test data will remain unused until those choices are frozen.

Exact ingredient matching cannot identify related batches or near-identical mixtures, so some dependence may remain.

## Verified grouped partition sizes

Using random seed 438 and exact matching on the seven ingredient columns:

| Partition | Rows | Distinct mixture compositions |
|---|---:|---:|
| Training | 597 | 256 |
| Validation | 253 | 86 |
| Final test | 180 | 86 |
| Total | 1,030 | 428 |

No recorded mixture composition is shared between partitions.

The configured fractions apply to mixture groups, not individual rows. Row proportions differ because mixture groups have different numbers of observations.

Only partition sizes and group separation have been checked. Final-test target values and model performance have not been examined.