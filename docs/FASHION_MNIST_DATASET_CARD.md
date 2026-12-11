# Dataset card: Fashion-MNIST

## Our investigation

How well can our multilayer neural network classify small grayscale clothing images into ten product categories?

We will investigate classification performance, class-specific confusion, optimization, and sensitivity to random initialization.

## Source and access

- **Dataset:** Fashion-MNIST.
- **Provider:** Zalando Research.
- **Authors:** Han Xiao, Kashif Rasul, and Roland Vollgraf.
- **Official source:** https://github.com/zalandoresearch/fashion-mnist
- **Paper:** https://arxiv.org/abs/1708.07747
- **License:** MIT, as stated by the official repository.
- **Download date:** December 11, 2026.
- **Download script:** `scripts/download_fashion_mnist.py`.
- **Local directory:** `data/local/fashion_mnist/`.

We retain attribution to the original authors. The upstream copyright and license notice must accompany any redistribution where required.

Raw files remain in the ignored local data directory.

## Observation and task

One observation is a 28 × 28 grayscale product image with one category label.

The prediction task is multiclass classification. The numerical labels identify categories; their ordering does not imply magnitude or similarity.

| Label | Category |
|---|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## Verified training-file inspection

- Training images: 60,000.
- Image dimensions: 28 × 28.
- Pixel values: Unsigned integers from 0 to 255.
- Training labels: 60,000.
- Categories: Ten.
- Observations per category: 6,000.
- Image and label headers have the expected format.
- Image and label counts agree.

Flattening an image will produce 784 numerical input features. We will preserve the image shape for visualization.

## File identity

Our downloader checks compressed files against the upstream published MD5 values.

| File | Published MD5 | Current access |
|---|---|---|
| `train-images-idx3-ubyte.gz` | `8d4fb7e6c68d591d4c3dfef9ec88bf0d` | Downloaded and verified |
| `train-labels-idx1-ubyte.gz` | `25c81989df183df01b3e8a0aad5dffbe` | Downloaded and verified |
| `t10k-images-idx3-ubyte.gz` | `bef4ecab320f06d8554ea6380940ec79` | Reserved; not loaded |
| `t10k-labels-idx1-ubyte.gz` | `bb300cfdad3c16e7a12a480ee83cd310` | Reserved; not loaded |

The official dataset provides 60,000 training and 10,000 test observations. We have inspected only the training files.

## Preprocessing plan

We will flatten images into a consistent pixel order and divide pixel values by 255.

Division by 255 is a fixed transformation based on the known encoding range. It does not estimate statistics from validation or test observations.

Any additional learned preprocessing must be fitted on training observations only.

## Evaluation boundaries

We will create reproducible stratified training and validation partitions from the official training set.

The official test set remains reserved until architecture, training settings, and evaluation procedures are frozen.

Any computational subset must be selected reproducibly and documented separately from a full-data experiment.

We will compare our network with a simple baseline and examine accuracy, class-specific metrics, confusion patterns, and uncertainty.

## Limitations

These small grayscale images omit color, fine detail, and much real-world context.

Performance on this benchmark does not establish performance on customer photographs or other image collections.

Different categories can have similar visual appearances. Balanced labels do not eliminate class-specific errors or guarantee representative sampling.

Image counts and labels do not establish independence between product images.

## Current status

Our training files are downloaded, checksum-verified, and structurally inspected.

Our package loader preserves raw uint8 images and aligned category labels.
It loads the training partition by default; test loading requires an explicit
request.

Our fixed preprocessing converts images into 784 float32 features in
row-major order and divides pixel values by 255. It estimates no statistics
from the data.

We use a dedicated NumPy image interface rather than expanding images into
a tabular DataFrame.

Twenty-one tests using constructed files verify decoding, alignment,
pixel order, scaling, partition selection, and invalid-input handling.
They do not require the original dataset or open the official test set.

Our development partitions are implemented and tested. Our neural-network implementation is available and tested. Our development evaluation is implemented and tested. Our teaching notebook documents mathematics, validation results, category-specific failures, and uncertainty. Final-test evaluation remains reserved.

## Package interfaces

- Loader: `src/dsm_project/data/fashion_mnist.py`.
- Loading function: `load_fashion_mnist`.
- Fixed preprocessing: `flatten_and_scale`.
- Tests: `tests/test_fashion_mnist_data.py`.
## Verified development partitions

We split only the official training partition, using stratification,
validation fraction 0.20, and random seed 438.

| Partition | Images | Images per category |
|---|---:|---:|
| Training | 48,000 | 4,800 |
| Validation | 12,000 | 1,200 |

Every official training observation appears exactly once across these
partitions. No observation positions overlap.

The official test files were not loaded or included in this split.

Our splitter returns image positions without fitting preprocessing or a model.
It explicitly rejects data marked as the official test partition.

Eighteen tests using constructed images verify coverage, balance,
reproducibility, partition boundaries, and invalid-input handling.

- Implementation: `src/dsm_project/data/fashion_mnist_splitting.py`.
- Tests: `tests/test_fashion_mnist_splitting.py`.

Our neural-network implementation is available and tested. Our development evaluation is implemented and tested. Our teaching notebook documents mathematics, validation results, category-specific failures, and uncertainty. Final-test evaluation remains reserved.

## Development evaluation record

We have evaluated both a reproducible development subset and the complete 48,000/12,000 training-validation partitions.

Settings, results, runtime limitations, and remaining analysis are documented in [our development record](FASHION_MNIST_DEVELOPMENT.md).

Official test files have not been loaded.


## Teaching investigation

[Our neural-network case study](../notebooks/supervised/03-fashion-mnist-neural-network.ipynb)
