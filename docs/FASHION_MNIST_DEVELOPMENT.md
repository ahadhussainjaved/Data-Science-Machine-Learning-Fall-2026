# Fashion-MNIST development experiments

## Purpose

We compare our NumPy neural network with a training-prior baseline and a scikit-learn neural network.

All results below use validation observations drawn from the official training set. Official test files have not been loaded.

## Shared settings

- Hidden layers: 64 and 32 ReLU units.
- Output: Ten-class softmax.
- Objective: Mean multiclass cross-entropy.
- L2 strength: Zero for both networks in this initial comparison.
- Optimizer: Mini-batch SGD without momentum.
- Learning rate: 0.05.
- Epoch budget: Ten.
- Batch size: 128.
- Random seed: 438.
- Pixel preprocessing: Fixed division by 255.
- Numerical CPU threads: One.

Initialization differs between implementations. A common seed does not produce identical initial weights or training trajectories.

These settings define an initial comparison, not a completed hyperparameter search.

## Experiment 1: Development subset

We first split the 60,000 official training observations into 48,000 training and 12,000 validation observations.

Within those boundaries, we selected stratified subsets of 6,000 training and 2,000 validation observations.

| Model | Accuracy | Balanced accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Training-prior baseline | 0.1000 | 0.1000 | 0.018182 | 2.302585 |
| Our network | 0.8280 | 0.8280 | 0.823070 | 0.521054 |
| Reference network | 0.8310 | 0.8310 | 0.825725 | 0.505962 |

Our training objective decreased from 2.363731 to 0.493748.

This experiment checked runtime and exercised the evaluation path before using the complete development partitions.

## Experiment 2: Complete development partitions

We retained the same architecture and training settings and used all 48,000 training and 12,000 validation observations.

| Model | Accuracy | Balanced accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Training-prior baseline | 0.100000 | 0.100000 | 0.018182 | 2.302585 |
| Our network | 0.868000 | 0.868000 | 0.865821 | 0.378040 |
| Reference network | 0.866583 | 0.866583 | 0.866377 | 0.377202 |

Our training objective decreased from 2.363808 to 0.353543.

Our observed fit time was approximately 13.53 seconds, compared with 4.71 seconds for the reference. These measurements describe one run on one machine.

Our implementation additionally computes full-training objectives and gradient norms after each epoch. The timing comparison therefore includes different monitoring overhead and is not a controlled optimizer-speed benchmark.

## Interpretation

Both networks substantially outperform the uniform training-prior baseline.

Our network has slightly higher validation accuracy, while the reference has slightly higher macro-F1 and lower log loss.

These small differences do not establish a reliable advantage across initialization seeds, splits, or populations.

The full-data experiment also performs more parameter updates than the subset experiment because each epoch contains more observations. Its improvement does not isolate the effect of sample size alone.

## Training status

Both networks completed the ten-epoch budget.

The reference reported a warning that its optimization had not converged before reaching that limit. Completing an epoch budget is not proof of convergence.

We have not selected new settings based on final-test performance.

## Notebook analysis and remaining work

Our teaching notebook examines class-specific errors, confusion patterns, example mistakes, and uncertainty. Wilson intervals are reported with their independence assumptions and limitations.

Any additional candidate comparisons must use a documented development selection rule. Final-test scoring remains reserved until the procedure is frozen.

## Reproduction

Implementation: `src/dsm_project/experiments/fashion_mnist.py`.

The default function call reproduces the subset design.

Passing `training_limit=None` and `validation_limit=None` uses the complete development partitions.