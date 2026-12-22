# Week 8 lecture notes: Model evaluation and performance optimization

[Week 8 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Comparison tables](#94-comparing-the-methods) · [Case study](#13-real-world-case-study-setting-the-alarm-level-for-wallet-fraud) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Calculate and explain the main metrics for classification and regression, and choose one that fits the problem. (LO4)
- Set a decision threshold from costs. (LO4, LO6)
- Design a validation method: holdout, K-fold, stratified, repeated or time-series split. (LO4)
- Put a confidence interval around a score, and compare two models fairly. (LO4)
- Explain the bias-variance trade-off with measured numbers, and use L1 and L2 regularization to control it. (LO4, LO5)
- Tune a model with grid search and random search without fooling yourself. (LO4, LO5)

## 2. Introduction

Building a model is now easy. A few lines of Python are enough. Knowing whether the model is **good**, and good enough **for this decision**, is the hard part.

This week answers three questions:

1. **What do we measure?** Metrics, thresholds and costs.
2. **How sure are we?** Cross-validation, bootstrap and fair comparison.
3. **How do we improve?** Regularization and tuning, without cheating by accident.

## 3. Why the topic matters

- **Bad evaluation is expensive.** A model that looked excellent in a report can lose money from its first day.
- **Small differences are often luck.** On 1,000 loans, changing only the random seed moved the ROC-AUC of one model from 0.67 to 0.85 (section 5.3).
- **Every choice of metric is a choice of values.** It decides whose mistakes count.
- **You will need it in your coursework.** A fair comparison is worth more marks than a slightly higher score.

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Confusion matrix** | Table of right and wrong predictions by class | 3 frauds caught, 1 missed |
| **Threshold** | Score above which we say "yes" | Flag when the score is at least 0.03 |
| **Precision** | Share of alarms that are real | 60% of flagged payments are fraud |
| **Recall** (sensitivity) | Share of real cases that are found | 75% of frauds are caught |
| **Specificity** | Share of negatives that are left alone | 67% of honest payments pass |
| **AUC** | Chance that a random positive scores above a random negative | 0.83 |
| **Class imbalance** | One class is much rarer than the other | 1 fraud in 100 payments |
| **Fold** | One part of the data in cross-validation | One fifth of the rows |
| **Bootstrap** | Resampling rows with replacement to see how much a score varies | 2,000 resamples |
| **Confidence interval** | A range of values that fit the data well | AUC 0.74 to 0.85 |
| **Regularization** | A penalty on complexity | Ridge, lasso |
| **Hyperparameter** | A setting chosen before training | `C`, `max_depth` |
| **Leakage** | Information from the test data slips into training | Scaling before splitting |

## 5. Theoretical explanation

### 5.1 Ranking first, threshold second

Most classifiers give a **score**. A threshold turns the score into a decision.

**Analogy.** An airport metal detector can be set to be very sensitive or less sensitive. The machine stays the same. Only the number of false alarms and missed objects changes.

![Ten payments in order of score with a threshold, and the confusion matrix](visualizations/ten_payments.png)

*From [notebook 1](notebooks/01_metrics_and_thresholds.ipynb), ten invented payments. Moving the dashed line changes all four counts.*

- The **ROC curve** (receiver operating characteristic) shows recall against the false positive rate for every threshold. The area under it is the **AUC**. A random guess gives 0.5.
- The **precision-recall (PR) curve** shows precision against recall. A random guess gives a flat line at the share of positives.

![ROC curve and precision-recall curve drawn from ten scores](visualizations/curves_by_hand.png)

### 5.2 Class imbalance

When fraud is 1 in 100, a model that always says "honest" has 99% accuracy. ROC-AUC can also look too comfortable. The false positive rate divides by the huge number of honest payments, so hundreds of false alarms look tiny. Precision divides by the number of alarms, so it shows them clearly. Saito and Rehmsmeier (2015) recommend the PR curve for this reason.

![ROC and precision-recall curves for three fraud models](visualizations/roc_vs_pr.png)

*Notebook 1, `wallet_transactions` (synthetic), 54 frauds among 5,000 test payments. The same three models look excellent on the left. On the right you can see that catching the last fifth of the frauds needs very many false alarms.*

**What to do about imbalance:** choose a suitable metric, stratify the folds, and lower the threshold. Class weights are another way. In notebook 1 they hardly changed the ranking (AUC 0.976 against 0.971), but they pushed the scores up, so that they were no longer honest probabilities.

### 5.3 Validation methods

![Four panels showing which rows are test data in each round](visualizations/splitters.png)

*[Notebook 2](notebooks/02_validation_and_bootstrap.ipynb). Orange is test data. On a file sorted by class, K-fold without shuffling puts all rare cases into the first two folds.*

- **Holdout:** split once. Quick, but the result depends on luck.
- **K-fold cross-validation:** every row is tested exactly once, in K rounds.
- **Stratified K-fold:** keeps the class shares equal in each fold. This is the normal choice for classification. Kohavi (1995) compared several methods and recommended ten-fold stratified cross-validation for model selection.
- **Repeated K-fold:** repeats the whole process with new shuffles.
- **Time-series split:** trains on the past and tests on the future.

![Histograms of ROC-AUC from many single splits and from 5-fold means](visualizations/holdout_spread.png)

*Notebook 2. One model, 150 random splits. On German credit (real), single splits gave an AUC from 0.67 to 0.85. The 5-fold mean moved far less.*

**Time changes everything.** On Nepal's yearly electricity demand (real data), a random forest had a mean absolute error of 0.28 TWh with shuffled folds and 1.42 TWh with a time-series split. The first figure was a dream: the model had seen the years on both sides of the gap.

### 5.4 The bootstrap

**Analogy.** You cooked for 300 guests and collected their scores. You cannot invite 300 new guests. But you can write the 300 scores on slips of paper, draw 300 slips with replacement, and calculate the average again. If you repeat this 2,000 times, you see how much the average could vary.

The middle 95% of the results is a **95% confidence interval**. For logistic regression on 300 German credit test loans, the AUC was 0.796 with an interval from 0.737 to 0.852. Report the interval, not only the number.

### 5.5 Bias and variance, measured

Week 5 gave a first look. In a simulation we know the true curve, so we can measure each part.

![Bias, variance, noise and total error against polynomial degree, and example fits](visualizations/bias_variance_measured.png)

| Polynomial degree | Bias squared | Variance | Noise | Sum | Measured error |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.467 | 0.024 | 0.250 | 0.741 | 0.744 |
| 4 | 0.051 | 0.058 | 0.250 | 0.359 | 0.359 |
| 6 | 0.002 | 0.079 | 0.250 | 0.331 | 0.332 |
| 12 | 0.001 | 0.205 | 0.250 | 0.456 | 0.452 |

*Notebook 2: 20 training rows, 300 simulated training sets.* The sum of the three parts matches the measured error. The best model is in the middle.

### 5.6 Regularization

Regularization is a **tax on large weights**. It adds a little bias and removes a lot of variance.

- **Ridge (L2)** taxes the squared weights. All weights shrink. None becomes exactly 0.
- **Lasso (L1)** (Tibshirani, 1996) taxes the absolute weights. Some become exactly 0, so it also selects features.
- **Elastic net** mixes both. It is useful when features come in similar groups.

![Ridge and lasso weight paths for 40 columns](visualizations/regularization_paths.png)

*[Notebook 3](notebooks/03_regularization_and_tuning.ipynb), `nepal_students` (synthetic), 80 training students and 40 columns, of which 20 are pure noise.*

| Model | Training RMSE | Test RMSE | Weights kept (of 40) |
|---|---:|---:|---:|
| No penalty | 4.24 | 9.14 | 40 |
| Ridge | 4.96 | 7.09 | 40 |
| Lasso | 5.75 | 6.63 | 4 |
| Elastic net | 5.05 | 6.52 | 16 |

The model without a penalty was best in training and worst in the test. Features must be **scaled** first. Otherwise the tax falls unfairly on features with small units.

### 5.7 Support vector machines (supporting topic)

An **SVM** (Cortes and Vapnik, 1995) looks for the boundary with the widest empty street between two classes. The width is called the **margin**. Only the points on or inside the street matter. They are the **support vectors**.

![Four SVM boundaries with different C and gamma](visualizations/svm_margin.png)

- **`C`** is the price of a point inside the street. A small `C` gives a wide street and a simpler model.
- A **kernel** compares two points as if they were in a richer space, so the boundary can be curved. The RBF kernel looks at how near they are.
- **`gamma`** says how quickly this influence fades. If it is too large, each point makes its own island.

### 5.8 Tuning without cheating

- **Grid search** tries every combination on a fixed net.
- **Random search** tries random combinations. When only a few settings matter, it finds good values with fewer tries (Bergstra and Bengio, 2012).
- **Leakage in tuning.** If any step has seen the test folds, the score is too good. In notebook 3, choosing 20 columns from pure noise *before* cross-validation gave an AUC of 0.94. Doing it inside the pipeline gave 0.51, which is the truth.
- **Selection bias.** `best_score_` is the highest of many noisy scores. With 100 loans it was 0.721, while nested cross-validation gave 0.666.

```mermaid
flowchart TB
    A["All data"] --> O["Outer loop: hold back one fold"]
    O --> T["Outer training part"]
    O --> H["Outer test fold"]
    T --> I["Inner loop: K-fold over all settings"]
    I --> B["Best settings, refit on the outer training part"]
    B --> S["Score on the outer test fold"]
    H --> S
    S --> M["Average over the outer folds = honest estimate of the whole procedure"]
```

## 6. Mathematical foundations

**AUC as a probability.** Let $s^{+}$ be the score of a random positive and $s^{-}$ the score of a random negative:

$$\text{AUC} = P(s^{+} > s^{-}) + \tfrac{1}{2}P(s^{+} = s^{-})$$

So AUC judges only the *order* of the scores. It says nothing about whether 0.8 really means 80%.

**Best threshold from costs.** Let $p$ be the true chance that a case is positive. A flag costs $(1-p) C_{FP}$ on average, and no flag costs $p C_{FN}$. Flag when the first is smaller:

$$t^{*} = \frac{C_{FP}}{C_{FP} + C_{FN}}$$

- $C_{FP}$: cost of a false alarm. $C_{FN}$: cost of a missed case.
- *Example.* Rs 100 and Rs 5,000 give $t^{*} = 100/5100 = 0.0196$. This needs well calibrated probabilities. If you are not sure, search for the threshold on validation data.

**Bias-variance decomposition.** For squared error at a point $x$, with $y = f(x) + \varepsilon$ and noise variance $\sigma^2$:

$$E\big[(y - \hat{f}(x))^2\big] = \underbrace{\big(E[\hat{f}(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{E\big[(\hat{f}(x) - E[\hat{f}(x)])^2\big]}_{\text{variance}} + \sigma^2$$

$E$ is the average over many training sets. $\hat{f}$ is the trained model.

**Regularized regression.** Choose the weights $w$ that minimize

$$\sum_{i=1}^{n}(y_i - x_i^T w)^2 + \lambda_1 \sum_{j} \lvert w_j \rvert + \lambda_2 \sum_{j} w_j^2$$

$\lambda_1 = 0$ gives ridge, $\lambda_2 = 0$ gives lasso, and both above 0 gives elastic net. Ridge has the exact solution $w = (X^T X + \lambda_2 I)^{-1} X^T y$.

**SVM.** With labels $y_i = \pm 1$, the soft-margin SVM minimizes

$$\frac{1}{2}\lVert w \rVert^2 + C\sum_{i=1}^{n} \max\big(0, \ 1 - y_i(w^T x_i + b)\big)$$

The margin has width $2/\lVert w \rVert$, so a small $\lVert w \rVert$ means a wide street. The second part is the **hinge loss**: it is 0 for points on the correct side and outside the street.

**Comparing two models on the same folds.** Let $d_k$ be the difference in fold $k$, with $J$ folds in total, mean $\bar{d}$ and variance $s_d^2$. The training sets overlap, so Nadeau and Bengio (2003) enlarge the variance:

$$t = \frac{\bar{d}}{\sqrt{\left(\frac{1}{J} + \frac{n_{test}}{n_{train}}\right) s_d^2}}$$

Compare $t$ with a t-distribution with $J-1$ degrees of freedom. Without the term $n_{test}/n_{train}$, small differences look "significant" far too often.

## 7. Important formulas

| Formula | What it calculates | When to use it | How to read it |
|---|---|---|---|
| $\frac{TP+TN}{TP+TN+FP+FN}$ | Accuracy | Balanced classes, equal costs | Compare with the baseline |
| $\frac{TP}{TP+FP}$ | Precision, $P$ | False alarms are costly | "Can I trust an alarm?" |
| $\frac{TP}{TP+FN}$ | Recall, $R$ | Missed cases are costly | "How many did we find?" |
| $\frac{TN}{TN+FP}$ | Specificity | Beside recall, in medicine | "How many healthy were left alone?" |
| $\frac{2PR}{P+R}$ | F1, the harmonic mean | One number for a rare class | Low if either part is low |
| $\frac{1}{n}\sum \lvert y_i-\hat{y}_i \rvert$ | MAE | Typical miss, in the original unit | Robust to a few large errors |
| $\frac{1}{n}\sum (y_i-\hat{y}_i)^2$ | MSE | As a training loss | Squared unit, hard to explain |
| $\sqrt{MSE}$ | RMSE | Large errors are much worse | Always at least as large as MAE |
| $1-\frac{\sum (y_i-\hat{y}_i)^2}{\sum (y_i-\bar{y})^2}$ | R-squared | Comparison with predicting the mean | 1 = perfect, 0 = no better than the mean, can be negative |
| $\frac{1}{K}\sum_k s_k$ | Cross-validated score | Choosing models | Report the spread too |

**Symbols.** $TP$, $TN$, $FP$, $FN$: true positives, true negatives, false positives, false negatives. $y_i$: actual value. $\hat{y}_i$: prediction. $\bar{y}$: mean of the actual values. $n$: number of rows. $s_k$: score in fold $k$ of $K$.

## 8. Step-by-step numerical examples

### Example 1: a full set of metrics

Ten payments, threshold 0.5: $TP = 3$, $FP = 2$, $FN = 1$, $TN = 4$.

- Accuracy: $(3+4)/10 = 0.70$
- Precision: $3/(3+2) = 0.60$
- Recall: $3/(3+1) = 0.75$
- Specificity: $4/(4+2) = 0.67$
- F1: $\frac{2 \times 0.60 \times 0.75}{0.60 + 0.75} = \frac{0.90}{1.35} = 0.67$

**Interpretation.** Three in four frauds are caught, but two in five alarms disturb an honest customer. "Always honest" would have an accuracy of 0.60, so 0.70 is only a modest improvement.

### Example 2: AUC by counting pairs

The fraud scores are 0.95, 0.85, 0.65 and 0.35. The honest scores are 0.70, 0.50, 0.40, 0.25, 0.15 and 0.05. There are $4 \times 6 = 24$ pairs.

| Fraud score | Honest scores below it |
|---:|---:|
| 0.95 | 6 |
| 0.85 | 6 |
| 0.65 | 5 (not 0.70) |
| 0.35 | 3 (0.25, 0.15 and 0.05) |

$\text{AUC} = (6+6+5+3)/24 = 20/24 = 0.833$

**Interpretation.** If you pick one fraud and one honest payment at random, the model ranks them correctly about 83% of the time.

### Example 3: errors for numbers

| Actual (lakh) | Predicted | Error | Absolute | Squared |
|---:|---:|---:|---:|---:|
| 100 | 110 | -10 | 10 | 100 |
| 120 | 115 | 5 | 5 | 25 |
| 150 | 150 | 0 | 0 | 0 |
| 180 | 170 | 10 | 10 | 100 |
| 200 | 225 | -25 | 25 | 625 |
| | | **Sum** | **50** | **850** |

- MAE: $50/5 = 10$ lakh. MSE: $850/5 = 170$. RMSE: $\sqrt{170} = 13.04$ lakh.
- The mean is 150. The squared distances from it are $2500+900+0+900+2500 = 6800$. R-squared: $1 - 850/6800 = 0.875$.

**Interpretation.** The typical miss is Rs 10 lakh. RMSE is larger because of the last house, which gives 625 of the 850 squared units.

### Example 4: a 3-fold cross-validation

The scores are 0.80, 0.74 and 0.77.

- Mean: $(0.80+0.74+0.77)/3 = 0.77$
- Differences: 0.03, -0.03 and 0. Squares: 0.0009, 0.0009 and 0.
- Standard deviation: $\sqrt{0.0018/2} = 0.03$

**Interpretation.** Report "0.77 (standard deviation 0.03 over 3 folds)". A rival with a mean of 0.78 is well inside this spread, so you cannot yet call it better.

### Example 5: ridge shrinkage on one feature

$x = (-2,-1,0,1,2)$ and $y = (-5,-1,0,3,3)$, both with mean 0. $\sum x_i y_i = 20$ and $\sum x_i^2 = 10$.

$$w = \frac{\sum x_i y_i}{\sum x_i^2 + \lambda}$$

- $\lambda = 0$: $20/10 = 2$
- $\lambda = 10$: $20/20 = 1$
- $\lambda = 40$: $20/50 = 0.4$

For lasso, subtract $\lambda/2$ from the top instead: $\lambda = 10$ gives $(20-5)/10 = 1.5$, and $\lambda = 40$ gives $(20-20)/10 = 0$.

**Interpretation.** Ridge makes the weight smaller and smaller but never 0. Lasso reaches 0 and drops the feature.

![Weight of one feature against regularization strength for ridge and lasso](visualizations/shrinkage_one_feature.png)

## 9. Algorithm explanation

### 9.1 K-fold cross-validation

1. Shuffle the rows (unless time matters) and divide them into K folds. For classification, do this within each class.
2. For each fold: train on the other K-1 folds, **including all preparation steps**, and score on this fold.
3. Report the mean and the spread.
4. Train the final model on all the training data.

**Use it** for choosing models on small and medium data. **Avoid the ordinary version** when rows follow time or when one person has several rows (use grouped folds).

### 9.2 Bootstrap interval

1. Draw $n$ test rows with replacement.
2. Calculate the score.
3. Repeat about 2,000 times and take the 2.5% and 97.5% points.

**Limit:** it shows luck in the test rows only. It does not show the effect of new training data or a changed world.

### 9.3 Tuning in five steps

1. Lock away a test set, or plan an outer loop.
2. Put scaling, encoding, selection and model in **one pipeline**.
3. Choose sensible ranges. Use a log scale for `C`, `gamma` and `alpha`.
4. Search with cross-validation. Start with random search, then look closer around the best region.
5. Judge the winner on the test set once, with an interval, beside the **default** settings.

![Grid search heat map and random search points for an SVM](visualizations/grid_vs_random.png)

*Notebook 3, German credit. Grid search tried 49 settings and reached a cross-validated AUC of 0.769. Random search tried 15 and reached 0.770 in about a third of the time. The default settings had 0.771. Tuning gained nothing here, and that is a real finding.*

![Validation curve over gamma and learning curve over training size](visualizations/learning_validation_curves.png)

*A **validation curve** (left) changes one setting. A **learning curve** (right) changes the amount of data. Here the validation score still rises with more loans, but slowly.*

### 9.4 Comparing the methods

**Validation methods**

| Method | Accuracy of the estimate | Computation | Scalability | Main limitation | Suitable use |
|---|---|---|---|---|---|
| **Holdout** | Low on small data, high on very large data | 1 fit | Excellent | One lucky or unlucky split | Millions of rows, final check |
| **K-fold, stratified** | Good | K fits | Good | Wrong for time or grouped rows | The normal choice |
| **Repeated K-fold** | A little better | K x repeats | Limited | Repeats are not independent | Small data |
| **Nested** | Good, also after tuning | Outer x inner x settings | Poor | Slow, gives no single model | Small data with tuning |
| **Time-series split** | Honest for forecasting | A few fits | Good | Little data in early rounds | Anything that changes over time |
| **Bootstrap** | Gives an interval | Only new scores, no new fits | Good | Assumes independent rows | Reporting uncertainty |

**Models on German credit** (real data, 1,000 loans, 30% default). The scores are means over 30 folds in [notebook 2](notebooks/02_validation_and_bootstrap.ipynb), with threshold 0.5. Times are for one core on our computer.

| Method | Accuracy | Precision | Recall | AUC (sd) | Training time (s) | Interpretability | Computation and scalability | Limitations | Suitable use |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| **Logistic regression** | 0.752 | 0.611 | 0.488 | 0.779 (0.031) | 0.008 | High | Very light, scales well | Straight-line effects | Regulated decisions |
| **Tree, depth 4** | 0.699 | 0.500 | 0.363 | 0.702 (0.037) | 0.005 | High | Very light, scales well | Unstable | Simple rules |
| **Random forest** | 0.760 | 0.707 | 0.351 | 0.794 (0.028) | 0.131 | Low | Heavier, runs in parallel | Large model | Strong default |
| **SVM, RBF kernel** | 0.762 | 0.688 | 0.385 | 0.788 (0.030) | 0.034 | Low | Kernel SVMs become slow with tens of thousands of rows | Needs scaling and tuning, no direct probabilities | Small, clean data with curved boundaries |

"Always repaid" has an accuracy of 0.70. The AUC gap between the random forest and logistic regression is 0.016. A naive test gives p = 0.0016, but the corrected test gives p = 0.24. So **the evidence for a winner is weak**, while the gap between logistic regression and the single tree is clear (corrected p = 0.0015).

## 10. Algorithm pseudocode

```text
NESTED-CV(data, settings, K_outer, K_inner)
    for each outer fold o
        train_o, test_o <- split of data
        for each setting s
            inner[s] <- mean score of s in K_inner-fold CV on train_o
        s* <- setting with the best inner score
        model <- fit(pipeline with s*, train_o)
        outer[o] <- score(model, test_o)
    return mean(outer), spread(outer)

ROC-CURVE(labels y, scores s)
    sort the rows by score, highest first
    TP <- 0, FP <- 0, points <- [(0, 0)]
    for each row (rows with equal scores together)
        if y = 1: TP <- TP + 1   else: FP <- FP + 1
        add (FP / negatives, TP / positives) to points
    return points

LASSO-COORDINATE-DESCENT(X, y, lambda)
    w <- 0
    repeat until w stops changing
        for each feature j
            rest <- y - X w + X[j] * w[j]
            pull <- X[j] . rest
            w[j] <- sign(pull) * max(|pull| - lambda / 2, 0) / (X[j] . X[j])
    return w
```

## 11. Python implementation

AUC by pairs and a bootstrap interval need only NumPy:

```python
import numpy as np


def auc(y, s):
    positive, negative = s[y == 1][:, None], s[y == 0][None]
    return np.mean((positive > negative) + 0.5 * (positive == negative))


y = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0])
s = np.array([0.95, 0.85, 0.70, 0.65, 0.50, 0.40, 0.35, 0.25, 0.15, 0.05])
print(round(auc(y, s), 3))  # 0.833

rng, scores = np.random.default_rng(42), []
for _ in range(2000):
    rows = rng.integers(0, len(y), len(y))
    if y[rows].min() != y[rows].max():  # both classes are needed
        scores.append(auc(y[rows], s[rows]))
print(np.percentile(scores, [2.5, 97.5]).round(2))  # very wide: ten rows are far too few
```

A safe tuning pattern in scikit-learn:

```python
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.stats import loguniform

pipeline = make_pipeline(StandardScaler(), SVC())           # scaling happens inside each fold
ranges = {"svc__C": loguniform(0.1, 1000), "svc__gamma": loguniform(1e-5, 1)}
inner = StratifiedKFold(3, shuffle=True, random_state=1)
outer = StratifiedKFold(5, shuffle=True, random_state=2)
search = RandomizedSearchCV(pipeline, ranges, n_iter=15, cv=inner, scoring="roc_auc", random_state=42)
# honest = cross_val_score(search, X, y, cv=outer, scoring="roc_auc")   # nested cross-validation
```

## 12. Visual illustrations

![2,000 bootstrap scores with a 95% interval](visualizations/bootstrap_interval.png)

*Notebook 2. Bootstrap scores for one test set of 300 real loans. The interval is more than 0.1 wide.*

![Expected cost against threshold](visualizations/cost_threshold.png)

*Notebook 1. With the assumed costs, the cheapest threshold is far below 0.5. Each step in the line is one fraud.*

## 13. Real-world case study: setting the alarm level for wallet fraud

| Step | Answer |
|---|---|
| **Problem** | A mobile-wallet company must decide which payments to stop and check by phone |
| **Why it matters** | Missed fraud loses money. False alarms lose customers. |
| **Data** | `wallet_transactions` (**synthetic**): 20,000 payments, about 1.1% fraud |
| **Method** | Logistic regression, stratified training, validation and test parts |
| **Main measures** | Expected cost, with recall and precision beside it. Accuracy is useless here: "always honest" scores 0.989. |
| **Assumed costs** | Rs 5,000 for a missed fraud, Rs 100 for a false alarm. **These are invented for teaching.** |
| **Result, threshold 0.5** | 35 of 54 frauds caught, 1 false alarm, test cost Rs 95,100 |
| **Result, threshold 0.030** (chosen on validation data) | 43 of 54 caught, 135 false alarms, test cost Rs 68,500 |
| **Uncertainty** | Only 54 test frauds. One fraud more or less changes the cost by Rs 5,000. |
| **Ethical risk** | Alarms may fall more often on people with a new phone or on migrant workers who travel. Check false alarms by group. |
| **Commercial risk** | Fraudsters adapt, so the costs and the fraud share will change. A threshold from last year may be wrong today. |
| **Deployment** | Review the threshold each month, log each decision, and let customers appeal quickly |

## 14. Dataset explanation

| Dataset | Kind | Rows | Used for |
|---|---|---:|---|
| `wallet_transactions` | **Synthetic** | 20,000 | Rare class, curves, costs |
| `kathmandu_property` | **Synthetic** | 1,500 | MAE and RMSE with one bad row |
| `german_credit` | **Real**, from the 1990s or earlier | 1,000 | Validation, comparison, tuning |
| Breast cancer (scikit-learn) | **Real** | 569 | Spread of single splits |
| `nepal_energy` | **Real** | 25 years for Nepal | Time-series split |
| `nepal_students` | **Synthetic** | 1,200 | Ridge, lasso, elastic net |

Results on synthetic data are **not** facts about Nepal. Sources and licences are in the [dataset catalogue](../docs/dataset-catalog.md).

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md).

## 16. Expected learning outcomes

After the workshop you should have built the metrics by hand, chosen a threshold from costs, put an interval on a score, and written one honest sentence that compares two models.

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| Reporting accuracy for a rare class | "Never fraud" scores 99% | Precision, recall, PR curve, cost |
| Always using threshold 0.5 | It assumes equal costs | Choose from costs on validation data |
| Scaling, selecting or oversampling before the split | Leakage | Put every step in the pipeline |
| Reporting `best_score_` as the final result | It is partly luck | Nested cross-validation or a fresh test set |
| Trying seeds until the score looks good | It is a hidden form of tuning on the test set | Fix the seed first, or report the spread |
| Shuffling time-ordered data | The model sees the future | Time-series split |
| Averaging fold scores and claiming "significant" | Folds are not independent | Corrected test, or report the paired differences |
| Forgetting the default settings | Tuning may have gained nothing | Always include the default as a baseline |

## 18. Limitations

- **No metric contains every value.** F1 ignores true negatives. AUC ignores calibration and costs. A cost matrix ignores harms that nobody priced.
- **Cross-validation estimates performance on similar data.** It cannot warn you about next year.
- **Intervals describe sampling luck.** They do not cover wrong labels or missing groups.
- **More tuning cannot repair weak features.** Our SVM on German credit gained nothing from 49 settings.
- **A significant difference can be useless,** and a useful difference can fail to be significant on small data.

## 19. Critical discussion

**When is a model "better"?** Dietterich (1998) showed that some popular tests for comparing learning algorithms claim a difference too often, because they ignore that the training sets overlap. Our own data shows this. The naive test called the random forest significantly better than logistic regression (p = 0.0016). The corrected test did not (p = 0.24). A large part of published "improvement" on small datasets may be of this kind. A good habit is to ask three questions: How large is the gap? How sure are we? Does it matter for the decision?

**Tuning as overfitting.** Cawley and Talbot (2010) argue that model selection can itself overfit, and that the resulting optimism can be as large as the differences between algorithms. This means that a comparison is unfair if one method was tuned for days and its rival was left on default settings. Give each method the same budget, and report that budget.

**Assumptions about data.** Bootstrap and K-fold assume independent rows. Repeated customers, families and villages break this. Labels are also imperfect. "Fraud" often means "fraud that somebody reported", so recall is measured against an incomplete truth. Loans that were refused have no outcome at all. Every credit score therefore learns from a filtered sample.

**Metrics and fairness.** An overall AUC can hide a group that the model serves badly. In the solutions, applicants aged 25 or under who would have repaid were flagged more often than older ones on German credit. When base rates differ between groups, several fairness measures cannot all be satisfied at once by an imperfect model (Chouldechova, 2017). Someone must choose, and the choice should be written down and defended.

**Privacy and scale.** Subgroup checks need sensitive data such as age, gender or caste. Holding this data creates its own risk. Collect it with consent, keep it separate, and use it for auditing only. On scale, nested cross-validation with a large model may cost more computing time, money and energy than the improvement is worth. With millions of rows, one good time-based holdout is often the better engineering choice.

**Commercial risk.** A cost matrix looks objective, but the numbers in it are estimates. Test how the decision changes when they are wrong by half or double. If the best threshold jumps, tell the manager. Agree **before** launch what result would stop the project. That makes it much harder to explain away a bad number later.

*For discussion:* a hospital can choose model A (recall 0.95, precision 0.10) or model B (recall 0.80, precision 0.40) for a disease with a cheap follow-up test. Who should decide, and what would you want to know first?

## 20. Summary

- Decide what a mistake costs before you choose a metric.
- Ranking (ROC, PR) and threshold (confusion matrix, cost) are two different questions.
- For rare classes, use precision, recall and the PR curve.
- Stratified K-fold is the normal choice. Time and groups need special splits.
- A score without an interval is incomplete.
- Error = bias squared + variance + noise. Regularization buys less variance with a little bias.
- Everything that learns goes inside the pipeline. Tune inside, judge outside.
- Compare models on the same folds, with the default settings and a simple baseline in the table.

## 21. Further reading

- Géron (2019), chapter 3, *Classification*, chapter 4, *Training Models* (regularized linear models) and chapter 5, *Support Vector Machines*. **[Core]**
- Zaki and Meira (2020), chapter 22, *Classification Assessment*, and chapter 21, *Support Vector Machines*. **[Core]**
- Bergstra, J. and Bengio, Y. (2012) 'Random search for hyper-parameter optimization', *Journal of Machine Learning Research*, 13, pp. 281-305.
- Cawley, G. C. and Talbot, N. L. C. (2010) 'On over-fitting in model selection and subsequent selection bias in performance evaluation', *Journal of Machine Learning Research*, 11, pp. 2079-2107.
- Chouldechova, A. (2017) 'Fair prediction with disparate impact: a study of bias in recidivism prediction instruments', *Big Data*, 5(2), pp. 153-163.
- Cortes, C. and Vapnik, V. (1995) 'Support-vector networks', *Machine Learning*, 20(3), pp. 273-297.
- Dietterich, T. G. (1998) 'Approximate statistical tests for comparing supervised classification learning algorithms', *Neural Computation*, 10(7), pp. 1895-1923.
- Kohavi, R. (1995) 'A study of cross-validation and bootstrap for accuracy estimation and model selection', *Proceedings of the 14th International Joint Conference on Artificial Intelligence*, pp. 1137-1144.
- Nadeau, C. and Bengio, Y. (2003) 'Inference for the generalization error', *Machine Learning*, 52, pp. 239-281.
- Saito, T. and Rehmsmeier, M. (2015) 'The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets', *PLoS ONE*, 10(3), e0118432.
- Tibshirani, R. (1996) 'Regression shrinkage and selection via the lasso', *Journal of the Royal Statistical Society: Series B*, 58(1), pp. 267-288.

Full details are in [references](../docs/references.md). Formulas are collected in the [formula reference](../resources/formula-reference.md).

## 22. Self-assessment questions

1. A model has TP = 40, FP = 10, FN = 60 and TN = 890. Calculate precision, recall and accuracy. Is it a good model?
2. The cost of a false alarm is Rs 200 and the cost of a missed case is Rs 1,800. What is the best threshold for calibrated probabilities?
3. Why is the training RMSE of ridge higher than that of ordinary least squares, and why is that acceptable?
4. You standardize the whole table and then run cross-validation. What is wrong?
5. When should you not shuffle before splitting?
6. Two models differ by 0.004 in AUC over five folds with a standard deviation of 0.03. What do you write in your report?
7. What do a small `C` and a large `gamma` each do to an RBF SVM?

<details>
<summary>Check your answers</summary>

1. Precision $40/50 = 0.80$. Recall $40/100 = 0.40$. Accuracy $930/1000 = 0.93$, but "always negative" would score 0.90. It depends on the costs: alarms can be trusted, yet most cases are missed.
2. $200/(200+1800) = 0.10$.
3. Ridge is not allowed to follow the training data as closely. The extra bias is acceptable when the fall in variance is larger, so that the error on new data goes down.
4. Leakage. The mean and standard deviation were calculated with the test folds included. Put the scaler inside the pipeline. (With simple scaling the damage is usually small. With feature selection or oversampling it can be huge.)
5. When the rows follow time and you will predict the future.
6. Something like: "The difference (0.004) is small compared with the variation between folds (0.03), so we found no clear winner. We chose the simpler model."
7. A small `C` widens the street and makes the model simpler. A large `gamma` makes each point's influence very local, so the boundary forms islands and overfits.

</details>
