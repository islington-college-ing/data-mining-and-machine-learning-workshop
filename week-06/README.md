# Week 6: Clustering

[Course home](../README.md) · Previous: [Week 5](../week-05/README.md) · Next: [Week 7](../week-07/README.md)

**In one line:** how to find groups in data that has no labels, and how to tell useful groups from imaginary ones.

**Learning Outcomes:** LO3, LO4, LO6

## Do it in this order

| Step | What | Time |
|---:|---|---:|
| 1 | Read the [lecture notes](lecture-notes.md) | 75 min |
| 2 | Follow the [workshop guide](workshop-guide.md) with the notebooks below | 2 h |
| 3 | Try the [exercises](exercises/exercises.md) | 2 h |
| 4 | Check the [solutions](solutions/solutions.ipynb) | 30 min |

## Notebooks

**In class:** the lecturer uses the [Week 6 lab slides](../slides/week-06-lab-clustering.pptx), with each step to follow.

| Notebook | What you do | Open in Colab |
|---|---|---|
| [1. K-Means from scratch](notebooks/01_kmeans.ipynb) | Watch every round, compare starting methods, choose $k$ | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-06/notebooks/01_kmeans.ipynb) |
| [2. Hierarchical clustering and DBSCAN](notebooks/02_hierarchical_and_dbscan.ipynb) | Read dendrograms, tune DBSCAN, find dense areas and anomalies | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-06/notebooks/02_hierarchical_and_dbscan.ipynb) |
| [3. Customer segmentation](notebooks/03_customer_segmentation.ipynb) | Segment shoppers, name the groups, then open the hidden answer | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-06/notebooks/03_customer_segmentation.ipynb) |

## Topics covered

Unsupervised learning · Euclidean and Manhattan distance · scaling · K-Means and k-means++ · inertia · hierarchical and agglomerative clustering · linkage and dendrograms · DBSCAN · elbow method · silhouette score · stability · adjusted Rand index · customer segmentation · anomaly detection · comparing algorithms

## Datasets

`nepal_retail_customers` (synthetic), `wallet_transactions` (synthetic), `telco_churn` (IBM's fictional sample) and `california_housing` (real). See the [dataset catalogue](../docs/dataset-catalog.md).

## Interactive lab

Open the [interactive labs](../interactive-labs/README.md) and use the clustering lab to change $k$, `eps` and `min_samples` live.
