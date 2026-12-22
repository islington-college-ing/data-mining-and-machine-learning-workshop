# Week 9 lecture notes: Dimensionality reduction and feature engineering

[Week 9 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Case study](#13-real-world-case-study-a-gene-test-from-1000-genes) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Explain the curse of dimensionality and show it with an example. (LO1, LO4)
- Carry out PCA by hand on two columns, and read a scree plot and loadings. (LO3)
- Explain the idea of t-SNE, and list what must not be read from its maps. (LO4, LO5)
- Compare filter, wrapper and embedded feature selection, and run them without leakage. (LO3, LO4)
- Build features from ratios, dates and text, and test whether they help. (LO3, LO6)

## 2. Introduction

A dataset with many columns is called **high-dimensional**. A small picture has 784 columns, one for each pixel. A gene test can have 20,000. More columns sound like more information. Often they are more noise, more cost and more ways to be wrong.

There are three responses:

1. **Feature extraction:** mix the columns into a few new ones (PCA, t-SNE).
2. **Feature selection:** keep some columns and drop the rest.
3. **Feature engineering:** build better columns from what you know about the problem.

The first two make the table smaller. The third often makes it larger, but more useful.

## 3. Why the topic matters

- **Speed and cost.** Fewer columns mean faster models. In medicine, each extra measurement costs money and blood.
- **Better predictions.** Useless columns can harm a model, as section 5.1 shows.
- **Seeing.** People can look at two dimensions, not 784.
- **Trust.** Ten clear inputs can be explained to a customer or a regulator.
- **Honesty.** Selecting features in the wrong place is one of the most common ways to publish a false result.

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Dimension** | One column | A pixel |
| **Covariance** | How two columns move together, in their own units | Maths and science marks |
| **Principal component** | A new axis: a weighted mix of the old columns | "Overall marks" |
| **Eigenvector / eigenvalue** | A direction / the variance along it | (0.707, 0.707) / 4.5 |
| **Explained variance** | Share of the total variance that a component keeps | 90% |
| **Loading** | The weight of an original column in a component | Income: 0.89 |
| **Scree plot** | Explained variance for each component | A falling bar chart |
| **Reconstruction** | Rebuilding the data from a few components | A slightly blurred digit |
| **Perplexity** | In t-SNE, roughly how many neighbours each point considers | 30 |
| **Filter, wrapper, embedded** | Three families of feature selection | F score, RFE, L1 |
| **RFE** | Recursive feature elimination: drop the weakest, refit, repeat | 1,000 genes to 60 |
| **TF-IDF** | A word's weight: frequent here, rare elsewhere | "food" in a review |

## 5. Theoretical explanation

### 5.1 The curse of dimensionality

As columns are added, points spread out and distances become alike. In [notebook 2](notebooks/02_tsne_and_visualization.ipynb) we drew 200 random points. With 2 columns, the furthest point was about 14 times further away than the nearest. With 10,000 columns it was only 1.04 times further. "Nearest neighbour" then means very little (Beyer et al., 1999).

**Analogy.** On one street, your neighbour is easy to find. In a city it is harder. If people could also differ in height above ground, age, taste and a thousand other ways, almost everyone would be equally "far" from you.

![Accuracy of two models falling as useless genes are added](visualizations/useless_columns.png)

*Synthetic gene data, [notebook 3](notebooks/03_feature_selection_and_engineering.ipynb). Ten good genes are always present. Adding 940 useless ones takes KNN from 0.88 to 0.47 and logistic regression from 0.93 to 0.61.*

Real data often suffers less, because its columns are related. The 784 pixels of a digit do not vary freely. That hidden simplicity is what PCA looks for.

### 5.2 PCA

**Plain language.** Turn the axes so that the first points along the longest direction of the cloud, the second along the next longest at a right angle, and so on. Keep the first few.

**Analogy.** A shadow of a pen can be a long line or a dot. PCA finds the lamp position that gives the most informative shadow.

![A cloud of points with its best and worst projection lines, and the variance at every angle](visualizations/pca_projection.png)

**Scale first.** PCA follows variance, and variance depends on units. On raw California housing data, the first component "kept" 95.0% of the variance and was almost only `total_rooms`. After standardizing, it kept 48.8% and described the size of the block. Pixels share one unit, so images are usually centred only.

**How many components?** Look for a bend in the scree plot, or keep enough for a target such as 90%. If a model follows, choose the number with cross-validation, because variance is not the goal.

![Scree plot and loadings for California housing](visualizations/scree_and_loadings.png)

*Real data. PC1 is block size, PC2 is position, and PC3 is mostly income. Four of eight components keep more than 90%.*

### 5.3 t-SNE

**Plain language.** For every point, list its likely neighbours. Then place all points on a page so that the same neighbours stay close.

**Analogy.** A seating plan made from a list of friendships. Friends sit together. The distance between two groups of strangers means nothing.

![PCA and t-SNE maps of 1,000 handwritten digits](visualizations/pca_vs_tsne.png)

*Real digits. PCA in two dimensions overlaps. t-SNE separates most digits, although it never saw the labels.*

**Perplexity** sets the size of the neighbourhood. Low values break the map into crumbs. High values merge groups. Try several, and several seeds.

![Six t-SNE maps of the same digits with three perplexities and two seeds](visualizations/tsne_perplexity.png)

*Same digits, same method. Rows differ only in the random seed, and columns only in the perplexity.*

**What you must not read from a t-SNE map**

1. The **size** of an island. Our widest group was really 10 times wider than its neighbour, and on the map they were the same (ratio 1.0).
2. The **distance** between islands. A true ratio of 5 became 2.
3. The **axes**. They have no meaning.
4. **Proof of groups.** The picture below comes from random numbers.

![PCA and three t-SNE maps of the same random noise, with clumps at low perplexity](visualizations/tsne_noise.png)

### 5.4 Feature selection

- **Filter.** Score each column against the target and keep the best. Examples: correlation, F score, mutual information. Fast, but it looks at columns one at a time.
- **Wrapper.** Fit a model, drop the weakest columns, and repeat (RFE). It tests columns together, but needs many fits.
- **Embedded.** The model selects while it learns. The **L1** penalty (the lasso; Tibshirani, 1996) sets weak weights to exactly zero. Tree importance is another example (Week 5).

**Correlation analysis** is a filter that ignores the target. If two columns correlate above, say, 0.9, one may be dropped. Take care. In the California data, `latitude` and `longitude` correlate at -0.92. Dropping latitude lowered R-squared from 0.611 to 0.517, because the two **together** give the location. Correlated is not the same as redundant.

### 5.5 Feature engineering

| Source | Idea | Example |
|---|---|---|
| **Ratios** | Compare with what is normal for this row | Monthly payment ÷ income |
| **Interactions** | One effect depends on another | Land area × road width |
| **Dates** | Put cycles on a circle; add seasons and holidays | $\sin(2\pi m/12)$, $\cos(2\pi m/12)$, monsoon flag |
| **Skewed numbers** | Take a logarithm | $\log(1 + \text{income})$ |
| **Text** | Count words, then weigh them by rarity | TF-IDF |
| **Images** | Learn them (Week 10) or reduce them with PCA | 784 pixels to 60 components |

Good features come from knowing the problem. Write down **why** a feature should help before you test it.

## 6. Mathematical foundations

### 6.1 PCA

Let $X$ be the data with each column centred, with $n$ rows and $d$ columns. The covariance matrix is

$$C = \frac{1}{n-1}X^{\top}X$$

We look for a direction $v$ of length 1 that gives the largest variance of the projection $Xv$:

$$\max_{v} \; v^{\top} C v \quad \text{subject to } v^{\top}v = 1$$

The solution satisfies

$$C v = \lambda v$$

- $v$ is an **eigenvector** of $C$: multiplying by $C$ changes its length and not its direction.
- $\lambda$ (lambda) is its **eigenvalue**. It equals $v^{\top}Cv$, the variance along $v$.
- The eigenvector with the largest $\lambda$ is the first component. The next is the second, at a right angle to it.

With $V_k$ holding the first $k$ eigenvectors as columns:

$$Z = X V_k \qquad \hat{X} = Z V_k^{\top} \qquad \text{explained share} = \frac{\lambda_1 + \dots + \lambda_k}{\lambda_1 + \dots + \lambda_d}$$

- $Z$ holds the new columns, called **scores**.
- $\hat{X}$ is the reconstruction. Its total squared error equals $(n-1)$ times the sum of the eigenvalues that were dropped.

So "keep the most variance" and "lose the least when rebuilding" are the same goal.

### 6.2 t-SNE

In the original space, the similarity of $j$ to $i$ comes from a normal curve:

$$p_{j \mid i} = \frac{\exp(-\lVert x_i-x_j\rVert^2/2\sigma_i^2)}{\sum_{k\neq i}\exp(-\lVert x_i-x_k\rVert^2/2\sigma_i^2)}$$

On the map, the similarity $q_{ij}$ comes from a curve with a fatter tail, $(1+\lVert y_i-y_j\rVert^2)^{-1}$, divided by its sum. Then gradient descent (Week 3) moves the map points to lower

$$KL = \sum_{i\neq j}p_{ij}\log\frac{p_{ij}}{q_{ij}}$$

- $x_i$ is a row of data and $y_i$ is its place on the map.
- $\sigma_i$ sets how far point $i$ looks. It is chosen to match the **perplexity**, $2^{H_i}$, where $H_i$ is the entropy of $p_{\cdot \mid i}$.
- $p_{ij} = (p_{j\mid i}+p_{i\mid j})/2n$.
- $KL$ is the Kullback-Leibler divergence: 0 when the two sets of similarities are equal.

A large $p$ with a small $q$ costs a lot, so separating true neighbours is punished. A small $p$ with a large $q$ costs little, so putting strangers together is nearly free. The method therefore protects neighbourhoods and says little about large distances.

### 6.3 Why L1 gives exact zeros

$$\text{loss}(w) + \lambda\sum_j\lvert w_j\rvert$$

Here $w_j$ is the weight of column $j$, and this $\lambda$ is a penalty strength, not an eigenvalue. Near zero, L2 (the square) costs almost nothing, so small weights survive. L1 costs the same for each unit down to zero. A weight whose benefit is smaller than $\lambda$ is pushed to exactly zero.

## 7. Important formulas

| Formula | What it calculates | When to use it |
|---|---|---|
| $\text{cov}(x,y) = \frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{n-1}$ | How two columns vary together | First step of PCA |
| $z = (x-\bar{x})\cdot v$ | Score of a row on component $v$ | Projecting a point |
| $\lambda_j/\sum_i\lambda_i$ | Share of variance of component $j$ | Scree plot |
| $F = \frac{\text{variance between classes}}{\text{variance inside classes}}$ | How well one column separates the classes | Filter selection |
| $\text{tf} \times \left(\ln\frac{1+N}{1+\text{df}}+1\right)$ | TF-IDF weight of a word | Text features |
| $\text{EMI} = \frac{Pr}{1-(1+r)^{-m}}$ | Monthly loan payment | A ratio feature for loans |

$\bar{x}$ and $\bar{y}$ are means and $n$ is the number of rows. tf is the count of the word in this document, df the number of documents with the word, and $N$ the number of documents. $P$ is the amount borrowed, $r$ the monthly interest rate, and $m$ the number of months.

**Example values**

- **F.** A gene is 1, 2, 3 in type A and 5, 6, 7 in type B. Between: $3(2-4)^2+3(6-4)^2 = 24$, divided by 1. Inside: $4/4 = 1$. So $F = 24$, a strong separation.
- **TF-IDF.** "good" appears twice in one of three reviews, and two of the three contain it: $2\times(\ln\frac{4}{3}+1) = 2.58$.
- **EMI.** Rs 5 lakh at 12% a year for 24 months: $r = 0.01$, so EMI is $500000\times0.01/(1-1.01^{-24}) = 5000/0.2124 = \text{Rs } 23{,}537$. With an income of Rs 60,000 the payment share is 0.39. The share says more than either number alone.

## 8. Step-by-step numerical examples

### Example 1: PCA on two columns

Five students have maths and science marks of (4,4), (5,3), (6,5), (7,7) and (8,6).

**Step 1. Centre.** The means are $30/5 = 6$ and $25/5 = 5$.

| Maths $x$ | Science $y$ | $x-6$ | $y-5$ | $(x-6)^2$ | $(y-5)^2$ | product |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | -2 | -1 | 4 | 1 | 2 |
| 5 | 3 | -1 | -2 | 1 | 4 | 2 |
| 6 | 5 | 0 | 0 | 0 | 0 | 0 |
| 7 | 7 | 1 | 2 | 1 | 4 | 2 |
| 8 | 6 | 2 | 1 | 4 | 1 | 2 |
| | | | **Sum** | **10** | **10** | **8** |

**Step 2. Covariance matrix.** Divide by $n-1 = 4$:

$$C = \begin{pmatrix}2.5 & 2\\ 2 & 2.5\end{pmatrix}$$

**Step 3. Eigenvalues.** Solve $\det(C-\lambda I) = 0$:

$$(2.5-\lambda)^2-4 = 0 \;\Rightarrow\; 2.5-\lambda = \pm2 \;\Rightarrow\; \lambda_1 = 4.5,\quad \lambda_2 = 0.5$$

Check: the eigenvalues add up to 5, the same as the two variances, $2.5+2.5$.

**Step 4. Explained variance.** $4.5/5 = 90\%$ and $0.5/5 = 10\%$.

**Step 5. First eigenvector.** Put $\lambda_1$ into $(C-\lambda I)v = 0$: $-2a+2b = 0$, so $a = b$. With length 1, $v_1 = (0.707, 0.707)$. The second is $v_2 = (0.707, -0.707)$.

**Interpretation.** Both marks count equally in the first component, so it measures the overall level. The second is maths minus science. One number per student keeps 90% of the variance.

### Example 2: projecting and rebuilding a point

Take the student with (8, 6).

- Centre: $(2, 1)$.
- Score on $v_1$: $2\times0.707+1\times0.707 = 2.12$.
- Rebuild: $(6, 5)+2.12\times(0.707, 0.707) = (7.5, 6.5)$.
- Error: $(0.5, -0.5)$, with length 0.71.

**Interpretation.** One number gives back almost the right marks. What is lost is that this student is better at maths than at science.

### Example 3: perplexity of one point

A point has three neighbours at distances 1, 2 and 4. With $\sigma = 1$:

- Weights: $e^{-1/2} = 0.607$, $e^{-4/2} = 0.135$, $e^{-16/2} = 0.0003$. The sum is 0.742.
- Probabilities: 0.817, 0.182 and 0.0005.
- Entropy: $H = 0.691$ bits, so perplexity is $2^{0.691} = 1.61$.

**Interpretation.** This point really considers between one and two neighbours. With $\sigma = 3$ the perplexity is 2.84, close to all three.

## 9. Algorithm explanation

**PCA.** 1. Standardize or centre. 2. Compute the covariance matrix. 3. Find eigenvalues and eigenvectors. 4. Sort them. 5. Keep $k$. 6. Project.

**t-SNE.** 1. Reduce with PCA to about 50 columns. 2. Find each $\sigma_i$ for the chosen perplexity. 3. Compute all $p_{ij}$. 4. Place the points at random, or from PCA. 5. Move them by gradient descent until the KL divergence stops falling.

**RFE.** 1. Fit a model on all columns. 2. Drop those with the smallest weights. 3. Fit again. 4. Stop at the wanted number.

### Comparison on measured results: reducing 784 pixels

From [notebook 1](notebooks/01_pca.ipynb), section 7: 4,000 training and 1,000 test digits (real MNIST).

| Components | KNN accuracy | Logistic regression accuracy | SVM accuracy |
|---:|---:|---:|---:|
| 2 | 0.436 | 0.442 | 0.478 |
| 10 | 0.886 | 0.804 | 0.915 |
| 30 | 0.944 | 0.887 | 0.955 |
| 60 | 0.939 | 0.901 | 0.959 |
| 784 (no PCA) | 0.929 | 0.904 | 0.959 |

Fitting and predicting with the SVM took 3.5 seconds on all pixels and 0.3 seconds with 30 components on our machine. KNN and logistic regression took under 0.3 seconds either way, so PCA saved them little. With 1,000 test digits, a gap of 0.01 is only ten digits.

![Accuracy and time against the number of PCA components for three models](visualizations/pca_accuracy_time.png)

### Comparison on measured results: choosing genes

From [notebook 3](notebooks/03_feature_selection_and_engineering.ipynb), section 7B: 60 synthetic samples for selection, 120 for testing, 1,000 genes, 60 of them informative.

| Criterion | Filter (F score) | Wrapper (RFE) | Embedded (L1) | Extraction (PCA) |
|---|---|---|---|---|
| **Test accuracy** (0.933 with all genes) | 1.000 | 1.000 | 1.000 | Not in this test. PC2 and PC3 alone reached 0.994 on all 180 rows in notebook 1. |
| **Genes kept** | 60 | 60 | 81 | All are still needed |
| **Precision** (kept genes that are informative) | 0.92 | 0.87 | 0.59 | Does not apply |
| **Recall** (informative genes that were kept) | 0.92 | 0.87 | 0.80 | Does not apply |
| **Selection time** | about 0.002 s | about 0.1 s | about 0.01 s | Very fast |
| **Interpretability** | High | High | High | Low: mixes of all genes |
| **Computation** | One pass | Many model fits | One model fit | One matrix calculation |
| **Scalability** | Excellent | Poor with many columns | Good | Good |
| **Main limitation** | Blind to pairs | Slow, can overfit | Unstable for related columns | Ignores the target |
| **Suits** | First cut from thousands | Final trimming | Linear models | Images, sensors |

Each informative gene in this data works alone, which favours the filter. When two columns mattered only **together**, the filter ranked them 13th and 17th of 30, and a random forest ranked them first and second.

### t-SNE beside PCA

From notebook 2, section 9, on 1,000 digits. KNN accuracy describes how well each picture keeps the digits apart. It is not a fair model score.

| | KNN accuracy | Trustworthiness | New rows? | Axes |
|---|---:|---:|---|---|
| All 784 pixels | 0.852 | 1.000 | Yes | Pixels |
| PCA, 2 components | 0.407 | 0.736 | Yes | Loadings |
| t-SNE, 2 dimensions | 0.856 | 0.966 | No | No meaning |

## 10. Algorithm pseudocode

```text
PCA(X, k)
    X <- X - column means            (and divide by the standard deviations if units differ)
    C <- transpose(X) * X / (n - 1)
    values, vectors <- eigen-decomposition of C, largest value first
    V <- first k vectors
    return scores X * V, vectors V, shares values / sum(values)

T-SNE(X, perplexity)
    for each row i: find sigma[i] by halving, so that the perplexity of p[.|i] matches
    P <- symmetric version of p
    Y <- small random positions, or the first two PCA scores
    repeat
        Q <- similarities of Y from the fat-tailed curve
        move Y against the gradient of KL(P, Q)
    until the steps are used up
    return Y

HONEST SELECTION WITH CROSS-VALIDATION(X, y, selector, model)
    for each fold
        fit the selector on the TRAINING part only
        fit the model on the selected columns of the training part
        score on the same columns of the test part
    return the mean score
```

## 11. Python implementation

```python
import numpy as np


def pca(X, k):
    centred = X - X.mean(axis=0)
    C = centred.T @ centred / (len(X) - 1)
    values, vectors = np.linalg.eigh(C)  # smallest first
    order = values.argsort()[::-1]
    values, vectors = values[order], vectors[:, order]
    return centred @ vectors[:, :k], vectors[:, :k], values / values.sum()


marks = np.array([[4, 4], [5, 3], [6, 5], [7, 7], [8, 6]], float)
scores, components, share = pca(marks, 1)
print(share)  # [0.9 0.1]
```

With scikit-learn, keep everything that learns inside one pipeline:

```python
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

with_pca = make_pipeline(StandardScaler(), PCA(n_components=0.9), LogisticRegression(max_iter=2000))
with_filter = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=20), LogisticRegression(max_iter=2000))
# cross_val_score(with_filter, X, y, cv=5) selects again inside every fold
```

`PCA(n_components=0.9)` keeps as many components as needed for 90% of the variance.

## 12. Visual illustrations

![Three digits rebuilt from 2, 10, 30, 100 and 784 components](visualizations/digit_reconstruction.png)

*Real digits. With 100 of 784 components, 92% of the variance is kept and the digits are easy to read.*

![Two scatter plots of gene data: the first component shows no tissue groups, the second and third separate three tissues](visualizations/pca_batch_effect.png)

*Synthetic genes. PC1 has 33% of the variance and is only a machine effect. PC2 and PC3 have 2% and separate the tissues.*

## 13. Real-world case study: a gene test from 1,000 genes

| Step | Answer |
|---|---|
| **Problem** | A laboratory wants to tell three tissue types apart with a small, cheap set of genes |
| **Data** | 180 samples and 1,000 genes. **Synthetic**, made to imitate the shape of real gene data. |
| **Exploration** | PC1 has a third of the variance and follows each sample's overall mean. It is a batch effect, not biology. |
| **Selection** | Filter, RFE and L1 on 60 samples, then a test on 120 others |
| **Result** | With all genes, test accuracy is 0.933. With any of the three selections it is 1.000. |
| **The trap** | Selecting 20 genes before cross-validation gave 0.60 on **shuffled** labels with 60 samples. The honest score was 0.34. |
| **Limitations** | The signal is stronger and cleaner than in real tissue. Real genes work in networks. |
| **Ethical risk** | A false gene list can lead to false hope, wasted trials and wrong treatment |
| **Commercial risk** | A test built on leaked accuracy fails when it meets new patients |
| **Deployment** | Fix the gene list and the model, then test once on samples from another hospital |

![Accuracy with leaked and with honest selection, for real and shuffled labels](visualizations/selection_leakage.png)

*The most important picture of the week. The orange bars on shuffled labels are discoveries of nothing.*

**Feature engineering in business data** (notebook 3, experiment D, synthetic data). A payment-to-income ratio raised the loan model's AUC from 0.7765 to 0.7894, better in 10 of 10 folds. Season features raised logistic regression on hotel cancellations from 0.7499 to 0.7606. They did not help a random forest. Small, honest gains like these are normal.

## 14. Dataset explanation

| Dataset | Kind | Size | Used for |
|---|---|---:|---|
| `mnist_small` | **Real** (MNIST subset) | 5,000 × 784 | PCA, reconstruction, t-SNE |
| `california_housing` | **Real** | 20,433 complete rows × 8 | Loadings, correlated columns |
| `gene_expression` | **Synthetic**, made by `dmml.synthetic` | 180 × 1,000 | Selection, leakage, batch effect |
| `nepal_loans`, `hotel_bookings` | **Synthetic** | 4,000 and 3,000 rows | Ratios and season features |
| `movie_sentences` | **Real** (Pang and Lee, 2005) | 10,662 sentences | TF-IDF |

Sources and licences are in the [dataset catalogue](../docs/dataset-catalog.md).

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md).

## 16. Expected learning outcomes

After the workshop you should be able to do a two-column PCA on paper, write a safe caption for a t-SNE map, and show with your own numbers why feature selection belongs inside the validation loop.

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| PCA on unscaled columns | It copies the column with the biggest units | Standardize, unless all units are the same |
| Selecting features before cross-validation | Scores become far too high | Put the selector in the pipeline |
| "95% of the variance, so nothing was lost" | Useful signal may have small variance | Check the model's score |
| Reading distances on a t-SNE map | They are not kept | Go back to the original columns |
| Showing one perplexity and one seed | The picture may be an accident | Show several, and state the settings |
| Using t-SNE columns as model inputs | New rows have no place on the map | Use PCA or selected columns |
| Dropping one of every correlated pair | The pair may matter together | Test before you drop |
| Adding features until one works | You are testing many ideas on the same data | Plan them first, keep a final test set |

## 18. Limitations

- **PCA sees straight lines only.** Curved structure needs other methods.
- **Components are hard to explain.** Each is a mix of every column.
- **t-SNE is slow on large tables** and gives a new map each time.
- **Feature selection is unstable with few rows.** Another sample gives another list. Exercise A2 measures this.
- **Engineered features carry our assumptions**, including wrong ones.

## 19. Critical discussion

**Selection bias in published science.** Ambroise and McLachlan (2002) looked again at gene studies that reported error rates near zero with only a few genes. The genes had been chosen with the test samples included. When selection was repeated inside each training fold, the error was no longer zero. Our experiment shows the size of the effect: meaningless labels reached 0.60 with three classes. This is not only a technical point. A reader cannot see the leak in the accuracy figure. It is visible only in the method section, so ask how and where features were chosen.

**Variance is not importance.** PCA assumes that large variation matters. In the gene data the largest variation came from the machine. Real laboratory data has the same risk when samples are processed on different days. Guyon and Elisseeff (2003) also warn that a column that is useless alone can be useful with others, so any one-at-a-time score can mislead.

**Should we stop using t-SNE figures?** Chari and Pachter (2023) argue that squeezing single-cell data into two dimensions must distort it, and that such maps can be counter-productive for exploration. Others give rules for better maps. Kobak and Berens (2019) recommend, among other steps, starting from PCA, which keeps more of the overall layout. Wattenberg, Viégas and Johnson (2016) show interactively how perplexity changes the story. A fair position is to use a map to raise questions, never to answer them. State the settings, and test every group in the original columns.

**Fairness and proxies.** Removing a sensitive column is not enough. Town, first language or loan purpose can stand in for ethnicity or gender, and an engineered ratio can hide the link further. PCA makes it worse: a component mixes everything, so nobody can point to the unfair part. Check results by group after reduction, not only the list of inputs.

**Cost and commercial value.** A feature has a price: collecting, storing, explaining and keeping it up to date. A ratio that adds 0.013 to AUC may still be worth keeping, because it needs no new data and customers understand it. A purchased data source with the same gain may not be.

*For discussion:* a bank can use 12 features that it can explain (AUC 0.79) or 40 components that it cannot (AUC 0.81). A refused customer has a right to ask why. Which would you choose?

## 20. Summary

- Many columns weaken distance and add noise. This is the curse of dimensionality.
- PCA turns the axes to keep the most variance. Eigenvalues give the variance and loadings give the meaning.
- PCA never sees the target, so high variance does not mean useful.
- t-SNE keeps neighbours. Sizes, gaps and axes on its map mean nothing, and noise can look like groups.
- Filters are fast, wrappers are thorough, and L1 selects while it learns.
- Anything that learns from rows goes inside the pipeline. Selecting first is leakage.
- Good engineered features come from knowing the problem. Gains are usually small and must be tested.

## 21. Further reading

- Zaki and Meira (2020), chapters 6 (high-dimensional data) and 7 (dimensionality reduction). **[Core]**
- Géron (2019), chapter 8, *Dimensionality Reduction*. **[Core]**
- Deisenroth, Faisal and Ong (2020), for the linear algebra behind PCA.
- Jolliffe, I. T. and Cadima, J. (2016) 'Principal component analysis: a review and recent developments', *Philosophical Transactions of the Royal Society A*, 374(2065), article 20150202.
- van der Maaten, L. and Hinton, G. (2008) 'Visualizing data using t-SNE', *Journal of Machine Learning Research*, 9, pp. 2579-2605.
- Wattenberg, M., Viégas, F. and Johnson, I. (2016) 'How to use t-SNE effectively', *Distill*.
- Kobak, D. and Berens, P. (2019) 'The art of using t-SNE for single-cell transcriptomics', *Nature Communications*, 10, article 5416.
- Chari, T. and Pachter, L. (2023) 'The specious art of single-cell genomics', *PLOS Computational Biology*, 19(8), article e1011288.
- Guyon, I. and Elisseeff, A. (2003) 'An introduction to variable and feature selection', *Journal of Machine Learning Research*, 3, pp. 1157-1182.
- Ambroise, C. and McLachlan, G. J. (2002) 'Selection bias in gene extraction on the basis of microarray gene-expression data', *Proceedings of the National Academy of Sciences*, 99(10), pp. 6562-6566.
- Tibshirani, R. (1996) 'Regression shrinkage and selection via the lasso', *Journal of the Royal Statistical Society: Series B*, 58(1), pp. 267-288.
- Beyer, K., Goldstein, J., Ramakrishnan, R. and Shaft, U. (1999) 'When is "nearest neighbor" meaningful?', *Database Theory: ICDT'99*, pp. 217-235.

Full details are in [references](../docs/references.md).

## 22. Self-assessment questions

1. Why can adding a useless column make KNN worse?
2. The eigenvalues are 6, 3 and 1. How much variance do the first two components keep?
3. Why is PCA fitted on the training data only?
4. A component keeps 1% of the variance. Can it be the most useful one? Give an example.
5. A t-SNE map shows group A close to B and far from C. What can you conclude?
6. What is the difference between feature selection and feature extraction?
7. A study selects 10 of 5,000 columns on all rows, then reports 96% with cross-validation. What do you say?
8. Why does a sine and cosine pair describe a month better than the numbers 1 to 12?

<details>
<summary>Check your answers</summary>

1. KNN adds up differences over all columns. A useless column adds random differences, so the nearest rows are no longer the most similar ones.
2. $(6+3)/10 = 90\%$.
3. The mean and the directions are learned from rows. Using test rows leaks information about them.
4. Yes. In the gene data, PC2 and PC3 had about 1% each and separated the tissues, while PC1 had 33% and was a machine effect.
5. Nothing about the distances. Only close neighbours inside a group can be read with some trust. Check in the original columns.
6. Selection keeps some original columns. Extraction makes new ones by mixing them, so the originals lose their separate meaning.
7. The score is too high, because the selection saw the test rows. Ask for the selection to be repeated inside each fold, or for a test on new data.
8. December and January are neighbours on the circle, but 12 and 1 are far apart as numbers.

</details>
