# Week 9: Dimensionality reduction and feature engineering

[Course home](../README.md) · Previous: [Week 8](../week-08/README.md) · Next: [Week 10](../week-10/README.md)

**In one line:** how to work with too many columns, how to build better ones, and how to avoid fooling yourself while you do it.

**Learning Outcomes:** LO3, LO4, LO5, with support for LO6

## Do it in this order

| Step | What | Time |
|---:|---|---:|
| 1 | Read the [lecture notes](lecture-notes.md) | 80 min |
| 2 | Follow the [workshop guide](workshop-guide.md) with the notebooks below | 2 h |
| 3 | Try the [exercises](exercises/exercises.md) | 2 h |
| 4 | Check the [solutions](solutions/solutions.ipynb) | 30 min |

## Notebooks

**In class:** the lecturer uses the [Week 9 lab slides](../slides/week-09-lab-dimensionality-reduction-and-feature-engineering.pptx), with each step to follow.

| Notebook | What you do | Open in Colab |
|---|---|---|
| [1. Principal component analysis](notebooks/01_pca.ipynb) | PCA by hand and from scratch, rebuild digits, measure accuracy and time | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-09/notebooks/01_pca.ipynb) |
| [2. t-SNE and visualization](notebooks/02_tsne_and_visualization.ipynb) | Map 784 pixels to two dimensions, change perplexity and seed, find false clusters | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-09/notebooks/02_tsne_and_visualization.ipynb) |
| [3. Feature selection and engineering](notebooks/03_feature_selection_and_engineering.ipynb) | Choose genes with and without leakage, build ratios, seasons and text features | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-09/notebooks/03_feature_selection_and_engineering.ipynb) |

## Topics covered

Curse of dimensionality · PCA, covariance, eigenvectors and eigenvalues · explained variance, scree plots and loadings · reconstruction · t-SNE and perplexity · high-dimensional visualization · filter, wrapper and embedded selection · RFE and L1 · correlation analysis · selection leakage · feature engineering for tables, dates and text · TF-IDF

## Datasets

MNIST digits (real, bundled with mlxtend), `california_housing` (real), `movie_sentences` (real), gene expression (synthetic, made in code), `nepal_loans` and `hotel_bookings` (synthetic). See the [dataset catalogue](../docs/dataset-catalog.md).

## Interactive lab

Open the [interactive labs](../interactive-labs/README.md) and use the dimensionality reduction lab to change the number of components and the perplexity live.
