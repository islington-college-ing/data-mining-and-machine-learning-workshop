# Week 2: CRISP-DM and data preparation

[Course home](../README.md) · Previous: [Week 1](../week-01/README.md) · Next: [Week 3](../week-03/README.md)

**In one line:** how a data mining project runs from business question to deployment, and how to turn messy data into a table that a model can learn from honestly.

**Learning Outcomes:** LO1, LO2, LO6

## Do it in this order

| Step | What | Time |
|---:|---|---:|
| 1 | Read the [lecture notes](lecture-notes.md) | 75 min |
| 2 | Follow the [workshop guide](workshop-guide.md) with the notebooks below | 2 h |
| 3 | Try the [exercises](exercises/exercises.md) | 2 h |
| 4 | Check the [solutions](solutions/solutions.ipynb) | 30 min |

## Notebooks

**In class:** the lecturer uses the [Week 2 lab slides](../slides/week-02-lab-crisp-dm-and-data-preparation.pptx), with each step to follow.

| Notebook | What you do | Open in Colab |
|---|---|---|
| [1. A complete CRISP-DM project](notebooks/01_crisp_dm_walkthrough.ipynb) | Take a loan-default problem through all six phases, then save the model and score a new application | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-02/notebooks/01_crisp_dm_walkthrough.ipynb) |
| [2. Cleaning and preprocessing](notebooks/02_cleaning_and_preprocessing.ipynb) | Clean a messy table, compare imputation and scaling, and watch leakage create a false score | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-02/notebooks/02_cleaning_and_preprocessing.ipynb) |

## Topics covered

CRISP-DM, all six phases · success criteria and costs · data quality · missing values (MCAR, MAR, MNAR) · imputation (median, most frequent, indicator, KNN) · noise and outliers · IQR rule · normalization, standardization and robust scaling · one-hot and ordinal encoding · feature engineering · data leakage · `Pipeline` and `ColumnTransformer` · saving a model · drift

## Datasets

`nepal_loans` (synthetic), a small messy table typed in the notebook (invented), and for the exercises `hotel_bookings` (synthetic) and `california_housing` (real). See the [dataset catalogue](../docs/dataset-catalog.md).

## Interactive lab

Open the [interactive labs](../interactive-labs/README.md) and look for the effect of scaling on a distance-based model such as K-nearest neighbours.
