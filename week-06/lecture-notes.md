# Week 6 lecture notes: Clustering

[Week 6 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Case study](#13-real-world-case-study-customer-segmentation) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Explain unsupervised learning, and calculate Euclidean and Manhattan distance. (LO1, LO3)
- Run K-Means by hand for two rounds, and explain why it stops. (LO3)
- Explain linkage, read a dendrogram, and label core, border and noise points for DBSCAN. (LO3)
- Choose the number of clusters with the elbow method, the silhouette score and stability, and say when each can mislead. (LO4)
- Compare the three methods on real and synthetic data, and defend a choice. (LO4)
- Judge a customer segmentation critically, including its commercial and ethical risks. (LO6)

## 2. Introduction

In Weeks 3 to 5 every row had an answer: a price, or "repaid". Most data has no answer column. **Unsupervised learning** looks for structure in the features alone.

**Clustering** is the best-known kind. It puts rows into groups, called **clusters**, so that rows in the same group are more alike than rows in different groups. That sentence hides two hard questions: what does "alike" mean, and how many groups should there be? This week is mostly about those two questions.

## 3. Why the topic matters

- **Labels are expensive.** A company has years of sales records, but nobody has marked each customer with a type.
- **It guides action.** Segments let a shop send one message to bulk buyers and another to online shoppers.
- **It finds the unusual.** Rows that fit no group may be errors, faults or fraud.
- **It is easy to misuse.** Clustering software always returns an answer. Nothing in the output says "there were no real groups here".

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Cluster** | A group of similar rows | Monthly bulk buyers |
| **Centroid** | The mean of all rows in a cluster | The average bulk buyer |
| **Inertia** | Total squared distance from rows to their own centroid | Lower means tighter groups |
| **Linkage** | How distance between two **groups** is measured | Closest pair, furthest pair |
| **Dendrogram** | A tree that shows which groups joined, and at what distance | A family tree of shoppers |
| **`eps`** | In DBSCAN, how far a point can see | 5 km |
| **`min_samples`** | In DBSCAN, how many points must be in sight to count as crowded | 100 blocks |
| **Core, border, noise** | In a crowd, at its edge, or alone | City centre, suburb, farm |
| **Silhouette** | How much closer a row is to its own cluster than to the next one | From -1 to 1 |
| **ARI** (adjusted Rand index) | How well two groupings agree, corrected for luck | 1 is identical, about 0 is chance |
| **Internal / external validation** | Judging clusters from the data alone / from outside information | Silhouette / churn rate |

## 5. Theoretical explanation

### 5.1 Distance, and why scaling matters

Every method here starts from distance. **Euclidean** distance is a straight line. **Manhattan** distance adds up the difference in each column, like walking along city blocks. Manhattan is less affected by one very large difference, because it does not square it.

Suppose shopper A is 25 years old and spends Rs 50,000 a year. B is 60 and spends Rs 50,500. C is 26 and spends Rs 52,000. On raw numbers the distance from A to B is about 501, and from A to C about 2,000. So B looks more like A, although B is 35 years older. The spend column has bigger numbers, so it decides alone.

Dividing each column by its typical spread (12 years and Rs 10,000 in this example) gives 2.92 for B and 0.22 for C. Now C is closest. In [notebook 3](notebooks/03_customer_segmentation.ipynb), the same K-Means scored an ARI of 0.995 on prepared columns and 0.212 on raw columns.

> **Scaling is a decision, not a cleaning step.** It says that one standard deviation of age matters as much as one standard deviation of spending. There is no target to tell you if that is wrong.

### 5.2 K-Means

**Plain language.** Pick $k$ centres. Send each row to its nearest centre. Move each centre to the middle of its rows. Repeat until nothing changes.

**Analogy.** A delivery company opens $k$ pick-up points, sees who uses each, then moves each one to the middle of its users.

![Five panels showing four centroids moving from one corner to the middle of four groups](visualizations/kmeans_iterations.png)

*From [notebook 1](notebooks/01_kmeans.ipynb). All four centroids start in one corner. Within a few rounds each has its own neighbourhood.*

**The start matters.** K-Means can stop at a **local minimum**, which is a poor answer that no single step can improve. **K-means++** (Arthur and Vassilvitskii, 2007) spreads the first centroids out. The first is random. Each later one is drawn with a probability that grows with its squared distance to the nearest centroid already chosen. On nine separate groups in notebook 1, 56% of k-means++ runs came within 1% of the best inertia, against 27.5% of random starts. Neither is 100%, so run several starts and keep the best (`n_init=10`).

![Histogram of final inertia for two starting methods, a bad result with centroids sharing a group, and a good result](visualizations/kmeans_initialization.png)

### 5.3 Hierarchical (agglomerative) clustering

**Plain language.** Every row starts as its own cluster. Join the two closest clusters. Repeat until one is left. "Agglomerative" means this bottom-up joining. Then cut the tree at the height that gives a useful number of groups.

**Analogy.** Building a family tree backwards, from cousins to common ancestors.

The key choice is **linkage**. Single linkage uses the closest pair, and can follow long chains. Complete linkage uses the furthest pair, and gives compact groups. Average linkage uses the mean of all pairs. **Ward** joins the pair that raises the inertia least, so it behaves much like K-Means.

![Three dendrograms of the same five values under single, complete and average linkage](visualizations/dendrogram_small.png)

*Five shoppers with 1, 2, 4, 8 and 13 visits. The height of a join is the distance at which it happened.*

### 5.4 DBSCAN

DBSCAN stands for *Density-Based Spatial Clustering of Applications with Noise* (Ester et al., 1996).

**Plain language.** A cluster is a crowded area, separated from others by empty space. Points that are not in any crowd are noise.

**Analogy.** Looking at a country from a plane at night. Packed lights are towns, whatever their shape. A single light in the hills belongs to none.

- A **core** point has at least `min_samples` points within `eps`, counting itself.
- A **border** point is not core, but lies within `eps` of a core point.
- **Noise** is everything else, with the label -1.

A cluster grows from one core point to the next while they are within `eps` of each other. You never say how many clusters you want.

**Choosing the settings.** Schubert et al. (2017) describe two common starting points for `min_samples`: 4 for two columns, or twice the number of columns. For `eps`, sort each point's distance to its `min_samples`-th nearest point and look for the bend in the curve (a **k-distance plot**). They also give warning signs: far more than about 30% noise, or one cluster that holds most of the data.

![DBSCAN dense areas on a map of California beside K-Means groups of the same map](visualizations/california_dbscan.png)

*Real 1990 census data, from [notebook 2](notebooks/02_hierarchical_and_dbscan.ipynb). DBSCAN finds dense areas around Los Angeles, San Diego and the San Francisco Bay, and calls 39% of the blocks noise. K-Means divides everyone among the same number of regions.*

### 5.5 How many clusters?

- **Elbow method:** plot inertia against $k$ and look for the bend. Inertia always falls, so never pick the lowest.
- **Silhouette score:** pick the $k$ with the highest mean silhouette.
- **Stability:** cluster two random samples and compare. Real groups come back.
- **Usefulness:** how many groups can the business act on?

![Inertia and silhouette against k for a town with four groups and for random points](visualizations/elbow_and_silhouette.png)

*The orange line comes from random points with no groups. Its inertia still bends, which could fool someone into seeing an elbow. Its silhouette stays flat, near 0.4.*

### 5.6 Internal and external validation

**Internal** measures, such as the silhouette, use only the data that was clustered. **External** measures compare with something outside it. If true labels exist, use the ARI. They rarely do, so compare the segments on a column that you did not use. In notebook 3, telecom segments built without the churn column had churn rates from 4% to 47%. That is good evidence that they are useful.

## 6. Mathematical foundations

**K-Means** tries to make this as small as possible:

$$J = \sum_{i=1}^{n} \lVert x_i - \mu_{c_i} \rVert^2$$

- $x_i$ is row $i$, and $n$ is the number of rows.
- $c_i$ is the cluster given to row $i$.
- $\mu_{c_i}$ (mu) is the centroid of that cluster.
- $\lVert \cdot \rVert^2$ is squared Euclidean distance. $J$ is the inertia.

**Why it always stops.** With the centroids fixed, sending each row to its nearest centroid gives the lowest possible $J$. With the labels fixed, the mean is the point with the smallest total squared distance to the rows. So neither step can raise $J$. There is a limited number of ways to split $n$ rows into $k$ groups, so $J$ cannot fall for ever. The method stops, but perhaps at a local minimum.

This also shows the hidden assumption. The mean and the squared distance suit **round groups of similar size**. K-Means with Manhattan distance would need medians instead of means.

**Silhouette** of row $i$ (Rousseeuw, 1987):

$$s_i = \frac{b_i - a_i}{\max(a_i, b_i)}$$

- $a_i$ is the mean distance to the other rows of its own cluster.
- $b_i$ is the mean distance to the rows of the nearest other cluster.
- $s_i$ near 1 is well placed, near 0 is on a border, and below 0 is probably in the wrong cluster.

**Adjusted Rand index** (Hubert and Arabie, 1985). Count the **pairs** of rows that two groupings put together:

$$\text{ARI} = \frac{\text{Index} - \text{Expected}}{\text{Maximum} - \text{Expected}}$$

- *Index* is the number of pairs together in both groupings.
- *Expected* is how many there would be by luck: (pairs together in the first × pairs together in the second) ÷ all pairs.
- *Maximum* is the average of the two "pairs together" counts.

Exercise A1 works through one example, with the result 0.324. Cluster numbers do not matter: calling a group "0" or "2" gives the same ARI.

## 7. Important formulas

| Formula | What it calculates | When to use it |
|---|---|---|
| $d(a,b) = \sqrt{\sum_j (a_j-b_j)^2}$ | Euclidean distance | Default for scaled numeric columns |
| $d(a,b) = \sum_j \lvert a_j-b_j\rvert$ | Manhattan distance | When single large differences should count less |
| $z = (x-\bar{x})/s$ | Standardized value | Before any distance-based method |
| $J = \sum_i \lVert x_i-\mu_{c_i}\rVert^2$ | Inertia | Comparing K-Means runs with the **same** $k$; elbow plot |
| $s_i = (b_i-a_i)/\max(a_i,b_i)$ | Silhouette of one row | Choosing $k$; finding badly placed rows |
| $\text{ARI}$ (section 6) | Agreement of two groupings | When labels exist; stability checks |

$a_j$ and $b_j$ are the values of two rows in column $j$. $\bar{x}$ and $s$ are the column's mean and standard deviation. The other symbols are explained in section 6.

**Example values.** For $a = (2, 3, 1)$ and $b = (5, 7, 1)$ the differences are 3, 4 and 0. Euclidean distance is $\sqrt{25} = 5$ and Manhattan distance is $7$.

## 8. Step-by-step numerical examples

### Example 1: two rounds of K-Means

Points: P1 (1,1), P2 (2,1), P3 (1,3), P4 (5,4), P5 (6,5), P6 (7,3). Take $k = 2$ and start at P1 and P2.

**Round 1. Assign.** Distances to $\mu_1 = (1,1)$ and $\mu_2 = (2,1)$:

| Point | To $\mu_1$ | To $\mu_2$ | Cluster |
|---|---:|---:|:-:|
| P1 (1,1) | 0.00 | 1.00 | 1 |
| P2 (2,1) | 1.00 | 0.00 | 2 |
| P3 (1,3) | 2.00 | 2.24 | 1 |
| P4 (5,4) | 5.00 | 4.24 | 2 |
| P5 (6,5) | 6.40 | 5.66 | 2 |
| P6 (7,3) | 6.32 | 5.39 | 2 |

For example, P4 to $\mu_1$ is $\sqrt{(5-1)^2 + (4-1)^2} = \sqrt{25} = 5$.

**Round 1. Update.**

- $\mu_1$ is the mean of P1 and P3: $\left(\frac{1+1}{2}, \frac{1+3}{2}\right) = (1, 2)$.
- $\mu_2$ is the mean of P2, P4, P5 and P6: $\left(\frac{2+5+6+7}{4}, \frac{1+4+5+3}{4}\right) = (5, 3.25)$.
- Inertia: $(1 + 1) + (14.0625 + 0.5625 + 4.0625 + 4.0625) = 24.75$.

**Round 2. Assign.**

| Point | To $(1, 2)$ | To $(5, 3.25)$ | Cluster |
|---|---:|---:|:-:|
| P1 | 1.00 | 4.59 | 1 |
| P2 | 1.41 | 3.75 | **1** (moved) |
| P3 | 1.00 | 4.01 | 1 |
| P4 | 4.47 | 0.75 | 2 |
| P5 | 5.83 | 2.02 | 2 |
| P6 | 6.08 | 2.02 | 2 |

**Round 2. Update.** $\mu_1 = \left(\frac{4}{3}, \frac{5}{3}\right) = (1.33, 1.67)$ and $\mu_2 = \left(\frac{18}{3}, \frac{12}{3}\right) = (6, 4)$. Inertia falls to 7.33.

**Round 3.** No label changes, so the method stops.

**Interpretation.** Inertia fell from 24.75 to 7.33 when one point moved. We started in a poor place and still reached the obvious answer. That is common with two clear groups, but not guaranteed.

### Example 2: silhouette of P3

- Own cluster: distances to P1 and P2 are 2 and 2.236. So $a = 2.118$.
- Other cluster: distances to P4, P5 and P6 are 4.123, 5.385 and 6. So $b = 5.169$.
- $s = (5.169 - 2.118)/5.169 = 0.590$.

**Interpretation.** P3 is well placed. The mean over all six points is 0.653.

### Example 3: single and complete linkage

Five shoppers made 1, 2, 4, 8 and 13 visits.

| Join | Single linkage (closest pair) | Complete linkage (furthest pair) |
|---:|---|---|
| 1 | {1} + {2} at 1 | {1} + {2} at 1 |
| 2 | {1,2} + {4} at $4-2 = 2$ | {1,2} + {4} at $4-1 = 3$ |
| 3 | {1,2,4} + {8} at $8-4 = 4$ | {8} + {13} at 5, because {1,2,4} to {8} is $8-1 = 7$ |
| 4 | {1,2,4,8} + {13} at 5 | {1,2,4} + {8,13} at $13-1 = 12$ |

**Interpretation.** Cut to two clusters. Single linkage gives {1, 2, 4, 8} and {13}. Complete linkage gives {1, 2, 4} and {8, 13}. Neither is wrong. They answer different questions.

### Example 4: DBSCAN by hand

Points: A (1,1), B (1,2), C (2,1), D (3,2), E (6,5), F (6,6), G (7,6), H (9,1). Use `eps = 1.5` and `min_samples = 3`.

| Point | Points within 1.5 | Count | Kind | Cluster |
|---|---|---:|---|:-:|
| A | A, B, C | 3 | core | 0 |
| B | A, B, C | 3 | core | 0 |
| C | A, B, C, D | 4 | core | 0 |
| D | C, D | 2 | border (C is core) | 0 |
| E | E, F, G | 3 | core | 1 |
| F | E, F, G | 3 | core | 1 |
| G | E, F, G | 3 | core | 1 |
| H | H | 1 | noise | -1 |

For example, C to D is $\sqrt{1^2 + 1^2} = 1.41$, which is within 1.5. B to D is 2, which is not.

![Eight points with circles of radius 1.5 showing six core points, one border point and one noise point](visualizations/dbscan_by_hand.png)

**Interpretation.** Two clusters and one outlier, and we never said how many clusters to find.

## 9. Algorithm explanation

| | K-Means | Agglomerative | DBSCAN |
|---|---|---|---|
| **Steps** | 1. Choose $k$ starts. 2. Assign. 3. Update. 4. Repeat 2 and 3 until stable. | 1. Every row alone. 2. Join the two closest groups. 3. Repeat. 4. Cut the tree. | 1. Find core points. 2. Grow a cluster from each through its core neighbours. 3. Attach border points. 4. Mark the rest as noise. |
| **You choose** | $k$ | Linkage and cut | `eps`, `min_samples` |
| **Use when** | Large table, round groups, everyone needs a group | Small table, and the relationships matter | Odd shapes, outliers expected, few columns |
| **Avoid when** | Long or uneven shapes, many outliers | More than about 10,000 rows | Groups of very different density, many columns |

### Comparison on measured results

The scores come from [notebook 2](notebooks/02_hierarchical_and_dbscan.ipynb), section 7, on four artificial shapes with known groups. Times are for one run on 8,000 rows and 6 columns on our machine (section 9 of the notebook). Yours will differ.

| Criterion | K-Means | Agglomerative (Ward) | Single linkage | DBSCAN |
|---|---|---|---|---|
| **ARI, round groups** | 0.99 | 0.99 | 0.99 | 0.94 |
| **ARI, two moons** | 0.24 | 0.65 | 1.00 | 1.00 |
| **ARI, stretched groups** | 0.00 | 0.00 | 1.00 | 1.00 |
| **ARI, different density** | 0.92 | 0.97 | 0.01 | 0.89 |
| **Time, 8,000 rows** | 0.13 s (10 starts) | 2.8 s | not timed | 0.11 s |
| **Precision and recall as an anomaly detector** | Not designed for it | Not designed for it | Not designed for it | 0.55 and 0.63 on synthetic wallet fraud (`eps` 1.5) |
| **Interpretability** | High: each group has an average member | High: the tree shows how groups relate | High, but chains are hard to describe | Medium: no average member for odd shapes |
| **Computation** | Grows with rows × $k$ × rounds | Compares all pairs, so four times the work for twice the rows, or more | Same | Fast with a spatial index and few columns, slow otherwise |
| **Scalability** | Very good | Poor: memory for every pair | Poor | Good in low dimensions |
| **Main limitation** | Round groups only, and outliers pull centroids | Early joins are never undone | One stray point can ruin it | One `eps` for all densities |
| **Suits** | Customer tables, compression | Taxonomies, small surveys | Thin shapes with clean gaps | Maps, outlier search |

![Sixteen small scatter plots comparing four clustering methods on four shapes](visualizations/clustering_shapes.png)

*No method wins every row. ARI replaces accuracy here, because cluster numbers have no fixed meaning.*

## 10. Algorithm pseudocode

```text
K-MEANS(X, k)
    centroids <- k rows chosen by k-means++
    repeat
        for each row x: label[x] <- nearest centroid
        for each cluster j: centroid[j] <- mean of the rows labelled j
    until no label changes
    return labels, centroids

AGGLOMERATIVE(X, linkage, wanted)
    groups <- one group for each row
    while there are more than `wanted` groups
        find the two groups with the smallest linkage distance
        join them and record the distance
    return groups

DBSCAN(X, eps, min_samples)
    label every row "noise"
    for each row p that has no cluster and is core
        start a new cluster and put p in it
        queue <- all points within eps of p
        while the queue is not empty
            take q from the queue
            if q has no cluster
                put q in this cluster
                if q is core, add all points within eps of q to the queue
    return labels
```

## 11. Python implementation

```python
import numpy as np


def k_means(X, k, seed=0):
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), k, replace=False)]
    while True:
        distance = np.linalg.norm(X[:, None] - centroids[None], axis=2)
        labels = distance.argmin(axis=1)
        new = np.array([X[labels == j].mean(axis=0) for j in range(k)])
        if np.allclose(new, centroids):
            return labels, centroids
        centroids = new


X = np.array([[1, 1], [2, 1], [1, 3], [5, 4], [6, 5], [7, 3]], float)
labels, centroids = k_means(X, 2)
```

This short version does not handle empty clusters. The shared code in `src/dmml/scratch/clustering.py` does. With scikit-learn:

```python
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

make_pipeline(StandardScaler(), KMeans(n_clusters=2, n_init=10, random_state=42)).fit_predict(X)
AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(X)
DBSCAN(eps=2.5, min_samples=2).fit_predict(X)
```

## 12. Visual illustrations

![Silhouette bars for every address with four clusters and with six clusters](visualizations/silhouette_plot.png)

*A silhouette plot. With four clusters the bands are long and similar. With six, true groups are cut and many bars are short.*

![Heat maps of clusters found, noise share and ARI for a grid of DBSCAN settings](visualizations/dbscan_grid.png)

*DBSCAN on the two moons. There is a safe area in the middle where small changes do nothing. To the left everything is noise. To the right the two moons join.*

## 13. Real-world case study: customer segmentation

The full work is in [notebook 3](notebooks/03_customer_segmentation.ipynb).

| Step | Answer |
|---|---|
| **Problem** | A retail chain wants to stop sending every customer the same message |
| **Data** | 900 **synthetic** shoppers with recency, visits, basket size, yearly spend, online share and age |
| **Preparation** | Logarithm of four long-tailed columns, then standardize all six |
| **Choosing $k$** | Silhouette is highest at $k = 4$ (0.611). Stability at 4 is 1.00. The inertia bends at 4. |
| **Segments** | Small and often (291), monthly big baskets (225), online regulars (228), rare visitors (156) |
| **Check** | The hidden answer was opened last: ARI 0.995 |
| **Why so good?** | The data was generated from four separate groups. Real shoppers are not. |
| **A harder case** | IBM's fictional telecom data has no clear $k$. The silhouette is about 0.4 from $k = 2$ to 8. We chose 4 for practical reasons. |
| **Commercial risk** | Paying for loyalty points for people who would come anyway |
| **Ethical risk** | Age is a feature, so an offer could exclude older people by design |
| **Deployment** | Keep the scaler and centroids. Assign new customers with `predict`. Check every few months that the segments still look the same. |

![Heat map of segment averages in standard deviations](visualizations/retail_profile_heatmap.png)

*A profile chart like this one is more useful to a manager than a scatter plot. Each row says what makes a segment different.*

![Customer segments shown on two columns and on three columns](visualizations/retail_segments_2d_3d.png)

*The four segments in two and in three dimensions. The data is synthetic, which is why the groups are so clean.*

## 14. Dataset explanation

| Dataset | Kind | Rows | Used for |
|---|---|---:|---|
| `nepal_retail_customers` | **Synthetic** | 900 | Segmentation with a hidden answer |
| `telco_churn` | **Fictional sample** by IBM | 7,043 | Segmentation without clear groups |
| `california_housing` | **Real** (1990 census) | 20,640 | DBSCAN on a map |
| `wallet_transactions` | **Synthetic** | 20,000 | Noise points as anomalies |
| Moons, blobs, town | **Artificial**, made in the notebook | 300 to 400 | Seeing what each method does |
| UCI Online Retail | **Real**, not run here | 541,909 | Instructions for your own project (Chen, 2015, CC BY 4.0) |

Sources and licences are in the [dataset catalogue](../docs/dataset-catalog.md).

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md).

## 16. Expected learning outcomes

After the workshop you should have a K-Means written by you, a labelled table of core, border and noise points, and a segment profile with names, actions and risks. You should be able to defend your choice of $k$ to someone who disagrees.

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| Clustering unscaled columns | The column with the biggest numbers decides alone | Handle long tails, then standardize |
| Choosing $k$ by the lowest inertia | It always falls as $k$ grows | Use silhouette, stability and usefulness |
| Including an ID or the target | The groups will reflect it | Remove both before clustering |
| Treating cluster numbers as fixed | "Cluster 2" can change on every run | Name clusters from their profile |
| One-hot encoding many categories and using K-Means | A mean of 0/1 columns is hard to interpret | Use few categories, or a method made for them |
| Comparing DBSCAN and K-Means by silhouette | It favours round groups | Use an outside measure or a map |
| Reading a cluster as a cause | Groups describe, they do not explain | Test actions with an experiment |

## 18. Limitations

- **Every method returns clusters**, even from random points.
- **Results depend on choices**: columns, scaling, distance, method and settings.
- **Many columns weaken distance.** With hundreds of columns, all points become almost equally far apart. Week 9 returns to this.
- **Missing values and text must be handled first.** None of these three methods accepts gaps.
- **Hierarchical clustering and DBSCAN have no natural way to place new rows.** You must run them again or add a classifier.

## 19. Critical discussion

**There is no assumption-free clustering.** Kleinberg (2002) listed three conditions that sound harmless: changing the units should not change the result, every grouping should be possible, and making groups tighter and further apart should not break them. He proved that no method can satisfy all three. Choosing an algorithm therefore means choosing which condition to give up. Hennig (2015) takes a practical view: whether a clustering is "true" depends on what it is for. A report should state its purpose first and its algorithm second.

**The elbow is weak evidence.** Schubert (2023) argues that the elbow method should be dropped, and that better alternatives exist. Our random-points experiment shows one reason: a bend appears even with no groups. It remains common in business reports, so you must be able to read it and to question it.

**Validation is circular if you are careless.** K-Means minimizes squared distance, and the silhouette then rewards short distances. On the moons, K-Means has the higher silhouette (0.49 against 0.32) and the wrong answer (ARI 0.24 against 1.00). See exercise A2.

**Testing on the discovery data.** After clustering, a test will nearly always report "significant" differences between the segments on the columns that built them. The method was told to make them differ. Only columns left out of the clustering, or new data, can count as evidence.

**Fairness and privacy.** Removing age or ethnicity does not remove their effect, because spending and location can stand in for them. Segments may lead to worse prices or service for some groups without anyone deciding to do so. In notebook 3, three behaviour columns gave nearly the same segments as all six (ARI 0.98), so the shop did not need to store age. Collect less when less will do.

**Commercial risk.** A segment is a snapshot. People move between groups, and seasons change behaviour. A company that builds teams and budgets around fixed segments may keep them long after they stop being true.

*For discussion:* a bank finds a cluster of customers who often withdraw cash just before payday. Should it offer them loans? Who benefits, who could be harmed, and what would you want to know first?

## 20. Summary

- Clustering groups rows without labels. Distance and scaling decide what "alike" means.
- K-Means alternates between assigning and averaging. It is fast, likes round groups, and depends on its start.
- Agglomerative clustering builds a tree. Linkage decides its shape. It does not scale to large tables.
- DBSCAN finds dense areas of any shape and marks the rest as noise. One `eps` cannot suit very different densities.
- Choose $k$ with several kinds of evidence, and compare with data that has no structure.
- Validate on something outside the clustering, and state the purpose.

## 21. Further reading

- Zaki and Meira (2020), chapters 13 (representative-based), 14 (hierarchical), 15 (density-based) and 17 (clustering validation). **[Core]**
- Géron (2019), chapter 9, *Unsupervised Learning Techniques*. **[Core]**
- Arthur, D. and Vassilvitskii, S. (2007) 'k-means++: the advantages of careful seeding', *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms*, pp. 1027-1035.
- Ester, M., Kriegel, H.-P., Sander, J. and Xu, X. (1996) 'A density-based algorithm for discovering clusters in large spatial databases with noise', *Proceedings of KDD-96*, pp. 226-231.
- Schubert, E., Sander, J., Ester, M., Kriegel, H.-P. and Xu, X. (2017) 'DBSCAN revisited, revisited: why and how you should (still) use DBSCAN', *ACM Transactions on Database Systems*, 42(3), article 19.
- Schubert, E. (2023) 'Stop using the elbow criterion for k-means and how to choose the number of clusters instead', *ACM SIGKDD Explorations Newsletter*, 25(1), pp. 36-42.
- Rousseeuw, P. J. (1987) 'Silhouettes: a graphical aid to the interpretation and validation of cluster analysis', *Journal of Computational and Applied Mathematics*, 20, pp. 53-65.
- Hubert, L. and Arabie, P. (1985) 'Comparing partitions', *Journal of Classification*, 2, pp. 193-218.
- Kleinberg, J. (2002) 'An impossibility theorem for clustering', *Advances in Neural Information Processing Systems 15*, pp. 463-470.
- Hennig, C. (2015) 'What are the true clusters?', *Pattern Recognition Letters*, 64, pp. 53-62.
- Chen, D., Sain, S. L. and Guo, K. (2012) 'Data mining for the online retail industry: a case study of RFM model-based customer segmentation using data mining', *Journal of Database Marketing & Customer Strategy Management*, 19(3), pp. 197-208.

Full details are in [references](../docs/references.md).

## 22. Self-assessment questions

1. Why must columns be scaled before K-Means, but not before a decision tree?
2. K-Means is run twice on the same data and gives different clusters. How can that happen, and what should you do?
3. Inertia is 400 at $k = 5$ and 350 at $k = 6$. Does this show that 6 is better?
4. What is the difference between a border point and a noise point?
5. Two methods both give an ARI of about 0 against the true labels. What does that mean?
6. Give one case where hierarchical clustering is a better choice than K-Means.
7. A colleague shows a scatter plot with five colours as proof that five customer types exist. What do you ask?

<details>
<summary>Check your answers</summary>

1. K-Means adds up differences across columns, so units matter. A tree looks at one column at a time and only asks "above or below this value?", so units do not matter.
2. Different random starts can lead to different local minima. Use k-means++ with several starts, keep the run with the lowest inertia, and fix the seed.
3. No. Inertia nearly always falls when $k$ grows. Look at the silhouette and the stability.
4. A border point lies within `eps` of a core point and joins its cluster. A noise point is not within `eps` of any core point.
5. Their agreement with the labels is no better than random grouping. The clusters might still be useful for another purpose.
6. A small table where the relationships matter, such as comparing 40 languages.
7. Ask which columns and scaling were used, how $k$ was chosen, whether the groups come back on a new sample, and whether they differ on something that was not used to build them. The colours were drawn by the algorithm, so they are not evidence.

</details>
