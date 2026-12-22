# Week 3: Regression and predictive modelling

[Course home](../README.md) · Previous: [Week 2](../week-02/README.md) · Next: [Week 4](../week-04/README.md)

**In one line:** how to predict numbers and probabilities with weighted sums, how such models are trained, and how to judge them honestly.

**Learning Outcomes:** LO1, LO3, LO4, LO5, LO6

## Do it in this order

| Step | What | Time |
|---:|---|---:|
| 1 | Read the [lecture notes](lecture-notes.md) | 90 min |
| 2 | Follow the [workshop guide](workshop-guide.md) with the notebooks below | 2 h |
| 3 | Try the [exercises](exercises/exercises.md) | 2.5 h |
| 4 | Check the [solutions](solutions/solutions.ipynb) | 30 min |

## Notebooks

**In class:** the lecturer uses the [Week 3 lab slides](../slides/week-03-lab-regression-and-predictive-modelling.pptx), with each step to follow.

| Notebook | What you do | Open in Colab |
|---|---|---|
| [1. Linear regression](notebooks/01_linear_regression.ipynb) | Fit a line in four ways, predict house prices with many features, and check the residuals on synthetic and real data | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-03/notebooks/01_linear_regression.ipynb) |
| [2. Gradient descent and polynomials](notebooks/02_polynomial_and_gradient_descent.ipynb) | Watch training succeed and diverge, then see curves underfit and overfit | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-03/notebooks/02_polynomial_and_gradient_descent.ipynb) |
| [3. Logistic regression](notebooks/03_logistic_regression.ipynb) | Build a credit model from scratch, compare it with a baseline, move the threshold, and classify three groups | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-03/notebooks/03_logistic_regression.ipynb) |

## Topics covered

Simple and multiple linear regression · normal equation · assumptions and residual checks · polynomial regression · cost functions (MSE, log loss) · gradient descent and learning rates · logistic regression · odds and sigmoid · binary and multiclass classification (softmax, one-vs-rest) · MAE, RMSE, R-squared · accuracy, precision, recall, ROC-AUC · baseline comparison · credit scoring and churn

## Datasets

`kathmandu_property`, `maize_yield` and `nepal_loans` (synthetic), `california_housing` and `german_credit` (real), and `telco_churn` (a fictional sample from IBM). The last three are downloaded on first use. See the [dataset catalogue](../docs/dataset-catalog.md).

## Interactive lab

Open the [interactive labs](../interactive-labs/README.md) and change the learning rate and the polynomial degree with sliders.
