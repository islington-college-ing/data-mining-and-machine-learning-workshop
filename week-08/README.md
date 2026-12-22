# Week 8: Model evaluation and performance optimization

[Course home](../README.md) · Previous: [Week 7](../week-07/README.md) · Next: [Week 9](../week-09/README.md)

**In one line:** how to measure a model honestly, how sure you can be about the result, and how to improve it without fooling yourself.

**Learning Outcomes:** LO3, LO4, LO5, LO6

## Do it in this order

| Step | What | Time |
|---:|---|---:|
| 1 | Read the [lecture notes](lecture-notes.md) | 90 min |
| 2 | Follow the [workshop guide](workshop-guide.md) with the notebooks below | 2 h |
| 3 | Try the [exercises](exercises/exercises.md) | 2 h |
| 4 | Check the [solutions](solutions/solutions.ipynb) | 30 min |

## Notebooks

**In class:** the lecturer uses the [Week 8 lab slides](../slides/week-08-lab-model-evaluation-and-performance-optimization.pptx), with each step to follow.

| Notebook | What you do | Open in Colab |
|---|---|---|
| [1. Metrics, thresholds and costs](notebooks/01_metrics_and_thresholds.ipynb) | Build the metrics and curves by hand, then set a fraud alarm from costs in rupees | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-08/notebooks/01_metrics_and_thresholds.ipynb) |
| [2. Validation and bootstrap](notebooks/02_validation_and_bootstrap.ipynb) | See how lucky one split can be, make intervals, measure bias and variance, compare models fairly | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-08/notebooks/02_validation_and_bootstrap.ipynb) |
| [3. Regularization and tuning](notebooks/03_regularization_and_tuning.ipynb) | Ridge and lasso paths, SVM, grid and random search, nested cross-validation | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-08/notebooks/03_regularization_and_tuning.ipynb) |

## Topics covered

Confusion matrix · accuracy · precision · recall · specificity · F1 · ROC and AUC · precision-recall curve · thresholds and costs · class imbalance · MAE, MSE, RMSE and R-squared · holdout · K-fold · stratified and repeated cross-validation · time-series split · bootstrap intervals · bias-variance trade-off (measured) · L1, L2 and elastic net · support vector machines · grid and random search · nested cross-validation · leakage · learning and validation curves · comparing models fairly

## Datasets

`wallet_transactions`, `nepal_students` and `kathmandu_property` (synthetic). `german_credit` (real, small, downloaded once), `nepal_energy` (real) and the breast cancer data that comes with scikit-learn (real). See the [dataset catalogue](../docs/dataset-catalog.md).

## Interactive lab

Open the [classification lab](../interactive-labs/README.md) and move the threshold slider. Watch precision and recall pull in opposite directions.
