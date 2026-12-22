# Week 5: Decision trees and ensemble learning

[Course home](../README.md) · Previous: [Week 4](../week-04/README.md) · Next: [Week 6](../week-06/README.md)

**In one line:** how a tree learns to ask good questions, and why a team of trees usually beats a single one.

**Learning Outcomes:** LO3, LO4, LO5, LO6

## Do it in this order

| Step | What | Time |
|---:|---|---:|
| 1 | Read the [lecture notes](lecture-notes.md) | 90 min |
| 2 | Follow the [workshop guide](workshop-guide.md) with the notebooks below | 2 h |
| 3 | Try the [exercises](exercises/exercises.md) | 2 h |
| 4 | Check the [solutions](solutions/solutions.ipynb) | 30 min |

## Notebooks

**In class:** the lecturer uses the [Week 5 lab slides](../slides/week-05-lab-decision-trees-and-ensemble-learning.pptx), with each step to follow.

| Notebook | What you do | Open in Colab |
|---|---|---|
| [1. Decision trees](notebooks/01_decision_trees.ipynb) | Choose splits by hand, build a tree, see it overfit, and prune it | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-05/notebooks/01_decision_trees.ipynb) |
| [2. Bagging and random forests](notebooks/02_bagging_and_random_forest.ipynb) | Average many trees, use out-of-bag rows, and catch the feature importance trap | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-05/notebooks/02_bagging_and_random_forest.ipynb) |
| [3. Boosting and XGBoost](notebooks/03_boosting_and_xgboost.ipynb) | Follow AdaBoost and gradient boosting step by step, then compare nine models on churn | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-05/notebooks/03_boosting_and_xgboost.ipynb) |

## Topics covered

Decision trees · entropy · information gain · Gini impurity · depth and pruning · regression trees · bootstrap samples · bagging · random forest · out-of-bag error · boosting · AdaBoost · gradient boosting · XGBoost · early stopping · impurity and permutation importance · bias-variance trade-off (first look) · customer churn

## Datasets

`hotel_bookings`, `nepal_loans` and `kathmandu_property` (synthetic), and `telco_churn` (IBM sample data about a fictional company, about 1 MB, downloaded once). See the [dataset catalogue](../docs/dataset-catalog.md).

## Interactive lab

Open the [classification lab](../interactive-labs/README.md) and compare the boundary of a single tree with that of a random forest.
