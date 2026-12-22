# Week 5 lecture notes: Decision trees and ensemble learning

[Week 5 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Comparison table](#96-comparing-the-methods) · [Case study](#13-real-world-case-study-keeping-telecom-customers) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Calculate entropy, Gini impurity and information gain, and use them to choose a split. (LO3)
- Explain why deep trees overfit, and control this with depth limits and pruning. (LO4)
- Explain bagging, random forest, AdaBoost, gradient boosting and XGBoost, and say what each one improves. (LO3, LO5)
- Use the terms bias and variance to compare single trees with ensembles. (LO4)
- Read feature importance critically, and avoid its most common trap. (LO4, LO5)
- Compare the methods fairly on a churn problem and recommend one, with its commercial risks. (LO4, LO6)

## 2. Introduction

A **decision tree** makes a prediction by asking a short list of yes/no questions. "Did the guest pay a deposit? Was the room booked more than a month ago?" People already think like this, so a small tree is easy to read and easy to question.

A single tree has a serious weakness. If you change the training data a little, you may get a very different tree. **Ensemble learning** repairs this. It trains many trees and combines their answers. The combined model is usually more accurate and more stable than any one tree. The price is that nobody can read it on one page.

## 3. Why the topic matters

- **Most business data is a table.** For tables of medium size, tree ensembles are still among the strongest methods (Grinsztajn, Oyallon and Varoquaux, 2022).
- **They need little preparation.** Trees do not need scaled features, and they find non-linear effects and interactions by themselves.
- **They show the bias-variance trade-off clearly.** You will meet this idea with every other model too.
- **They are easy to misuse.** Default feature importance can mislead a whole project team, as this week shows.

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Root, node, leaf** | First question, any question, end point with an answer | "Deposit paid?" |
| **Depth** | Largest number of questions from root to leaf | 3 |
| **Impurity** | How mixed the classes in a node are | Entropy, Gini |
| **Information gain** | Fall in impurity caused by a split | 0.610 bits |
| **Pruning** | Making a tree smaller to reduce overfitting | Cost-complexity pruning |
| **Ensemble** | A group of models whose answers are combined | A random forest |
| **Weak learner** | A model a little better than guessing | A tree with one split |
| **Stump** | A tree with exactly one split | "At most 3.5 years?" |
| **Bootstrap sample** | Rows drawn at random **with replacement**, as many as the original | Some rows twice, some never |
| **Out-of-bag (OOB) rows** | Rows that one tree's bootstrap sample missed | About 37% |
| **Residual** | What is still wrong: actual minus predicted | 220 - 140 = 80 |
| **Learning rate** | How big a step each new tree takes | 0.05 |
| **Churn** | A customer leaving a service | Ending a phone contract |

## 5. Theoretical explanation

### 5.1 How a tree grows

A tree starts with all the training rows in one node. It tries every feature and every possible threshold. It keeps the split that leaves the children as pure as possible. Then it does the same inside each child, until a stopping rule says stop. This method is called **CART** (classification and regression trees).

The search is **greedy**: it takes the best split now and never looks ahead. So the final tree is good, but it is not guaranteed to be the best possible tree.

![Three bar charts of ten bookings, split by deposit, by season and by booking time](visualizations/lodge_splits.png)

*Ten invented bookings from [notebook 1](notebooks/01_decision_trees.ipynb). The deposit question gives one pure group. The season question separates almost nothing.*

**Regression trees** predict a number. Each leaf predicts the **mean** of its training rows, and splits are chosen to reduce the variance (squared error). The prediction is a staircase. A regression tree therefore cannot predict anything above or below the values it has seen.

![House price against built area, with regression trees of depth 1, depth 3 and unlimited depth](visualizations/regression_trees.png)

*Synthetic house prices. Depth 1 is too simple. Unlimited depth copies the noise of single houses.*

### 5.2 Depth and pruning

A tree with no limits keeps splitting until every leaf is pure. It then scores 100% on training data and has learned the noise.

![Training and validation ROC-AUC for trees of depth 1 to 20](visualizations/tree_depth.png)

*Notebook 1, `hotel_bookings` (synthetic). Validation performance is best at depth 4. After that, only the training score improves.*

- **Pre-pruning** stops early: `max_depth`, `min_samples_leaf`, `min_samples_split`. It is quick, but it can stop just before a useful split.
- **Post-pruning** grows the full tree and then removes branches that do not pay for their size: `ccp_alpha` in scikit-learn.

### 5.3 Bias and variance: a first look

Think of an archer who shoots many arrows.

- **High bias:** the arrows land close together, but away from the target. The model is too simple and is wrong in the same way each time.
- **High variance:** the arrows are centred on the target but widely spread. The model is too sensitive, so each training set gives a different answer.

![Predictions from many training sets for a shallow tree, a deep tree and bagged trees](visualizations/bias_variance_trees.png)

*Notebook 2, simulated data where the truth (dashed) is known. Each thin line is a model from a different training set.*

| Model | Bias squared | Variance | Sum |
|---|---:|---:|---:|
| Shallow tree (depth 1) | 0.071 | 0.050 | 0.121 |
| Deep tree | 0.001 | 0.163 | 0.164 |
| Bagging, 30 deep trees | 0.001 | 0.079 | 0.080 |

Bagging keeps the low bias of a deep tree and removes about half of its variance here. Week 8 measures this trade-off for other models.

### 5.4 Two ways to build a team of trees

```mermaid
flowchart LR
    subgraph BAG["Bagging and random forest: side by side"]
        D1["Data"] --> S1["Bootstrap 1"] --> T1["Deep tree 1"] --> V["Average or vote"]
        D1 --> S2["Bootstrap 2"] --> T2["Deep tree 2"] --> V
        D1 --> S3["Bootstrap 3"] --> T3["Deep tree 3"] --> V
    end
    subgraph BOOST["Boosting: one after another"]
        D2["Data"] --> U1["Small tree 1"] -->|"errors left"| U2["Small tree 2"] -->|"errors left"| U3["Small tree 3"] --> W["Weighted sum"]
    end
```

- **Bagging** (bootstrap aggregating; Breiman, 1996) trains deep trees on different bootstrap samples and averages them. It mainly reduces **variance**. *Analogy:* asking many people to guess the number of oranges in a basket and taking the average.
- **Random forest** (Breiman, 2001) also hides some columns at every split, so that the trees are less alike. *Analogy:* a committee in which each member sees only some of the papers, so they cannot all make the same mistake.
- **AdaBoost** (Freund and Schapire, 1997) trains one small tree at a time. Rows that were classified wrongly get more weight in the next round. *Analogy:* a teacher who gives extra time to the questions the class got wrong.
- **Gradient boosting** (Friedman, 2001) trains each new tree on the residuals of the model so far. *Analogy:* a golfer. The first shot gets close, and each later shot covers part of the distance that is left.
- **XGBoost** (Chen and Guestrin, 2016) is gradient boosting with regularization, handling of missing values and fast parallel split finding.

Boosting mainly reduces **bias**. Because it keeps correcting, it can also start to fit noise.

### 5.5 Out-of-bag error

Each bootstrap sample misses about 36.8% of the rows. A tree has never seen those rows, so it can be tested on them. Averaging these tests over the forest gives the **out-of-bag error**. It is close to a cross-validation result and costs almost nothing extra. In notebook 2, our bagging loop had an OOB AUC of 0.759 and a test AUC of 0.756 on `nepal_loans` (synthetic).

### 5.6 Feature importance

| | Impurity importance | Permutation importance |
|---|---|---|
| Question | How much did this feature reduce impurity in training? | How much worse is the model if I shuffle this feature? |
| Data used | Training data | Should be unseen data |
| Cost | Free | Many extra predictions |
| Main weakness | Favours features with many different values | Shares or hides the importance of correlated features |

![Two importance charts. A random number ranks fourth by impurity and near zero by permutation](visualizations/importance_trap.png)

*Notebook 2, `nepal_loans` (synthetic). We added a random number. Impurity importance ranked it 4th of 28 columns. Permutation importance on test data put it near zero.*

Strobl et al. (2007) studied this bias in depth. Neither measure shows a cause.

## 6. Mathematical foundations

**Impurity.** For a node with $K$ classes and class shares $p_1, \dots, p_K$:

$$H = -\sum_{k=1}^{K} p_k \log_2 p_k \qquad\qquad G = 1 - \sum_{k=1}^{K} p_k^2$$

$H$ is entropy, in bits. $G$ is Gini impurity. If $p_k = 0$, that term of the entropy counts as 0. With two classes, entropy runs from 0 to 1 and Gini from 0 to 0.5. Both are highest at a 50/50 mix.

![Entropy, Gini impurity and error rate against the share of class 1](visualizations/impurity_curves.png)

**Variance of an average.** Let each of $B$ trees have variance $\sigma^2$, and let $\rho$ be the correlation between any two trees. Then

$$\text{Var}\left(\frac{1}{B}\sum_{b=1}^{B} T_b(x)\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$$

Adding trees removes only the second term. The first term falls only if the trees become less alike. This explains why a random forest hides columns.

**Gradient boosting as gradient descent.** In Week 3, gradient descent changed *weights* step by step. Here the thing we change is the *prediction* $F(x_i)$. For the loss $\frac{1}{2}(y_i - F(x_i))^2$, the negative gradient is

$$-\frac{\partial L}{\partial F(x_i)} = y_i - F(x_i)$$

This is the residual. So "fit a tree to the residuals and add a small part of it" is one step of gradient descent. For classification with log-loss, the same calculation gives $y_i - p_i$, where $p_i$ is the predicted probability.

## 7. Important formulas

| Formula | What it calculates | When to use it | How to read it |
|---|---|---|---|
| $H = -\sum_k p_k \log_2 p_k$ | Entropy of a node | Choosing splits | 0 = pure |
| $G = 1 - \sum_k p_k^2$ | Gini impurity of a node | The default in scikit-learn, a little faster | 0 = pure |
| $IG = H_{\text{parent}} - \sum_j \frac{n_j}{n} H_j$ | Information gain of a split | Comparing splits | Higher is better |
| $R_\alpha(T) = R(T) + \alpha \lvert T \rvert$ | Cost of a tree, including its size | Post-pruning | Higher $\alpha$, smaller tree |
| $\alpha_m = \frac{1}{2}\ln\frac{1-\varepsilon_m}{\varepsilon_m}$ | Vote of stump $m$ in AdaBoost | Boosting by weights | 0 when the error is 0.5 |
| $F_m = F_{m-1} + \eta h_m$ | Boosted model after round $m$ | Gradient boosting | Small $\eta$ needs more trees |
| $w^{*} = -\frac{G_j}{H_j + \lambda}$ | Best value of an XGBoost leaf | Regularized boosting | Higher $\lambda$, more cautious leaf |

**Symbols.** $p_k$: share of class $k$. $n_j$: rows in child $j$, out of $n$ in the parent. $R(T)$: total impurity in the leaves. $\lvert T \rvert$: number of leaves. $\alpha$ in pruning is the price of a leaf, while $\alpha_m$ in AdaBoost is a vote: the same letter with two meanings. $\varepsilon_m$: weighted error of stump $m$. $\eta$ (eta): learning rate. $h_m$: the tree added in round $m$. $G_j$ and $H_j$ in the last row are **not** Gini and entropy. They are the sums of the first and second derivatives of the loss over the rows in leaf $j$. $\lambda$: regularization strength.

*Pruning example.* Tree A has 15 leaves and total impurity 0.36. Tree B has 5 leaves and impurity 0.38. With $\alpha = 0.001$, A costs $0.36 + 0.015 = 0.375$ and B costs $0.38 + 0.005 = 0.385$, so keep A. With $\alpha = 0.004$, A costs $0.42$ and B costs $0.40$, so B is better.

## 8. Step-by-step numerical examples

### Example 1: entropy, Gini and information gain

Ten bookings: 4 cancelled and 6 kept. Five guests paid no deposit, and 4 of those cancelled. Five paid a deposit, and none of those cancelled.

**Step 1. Parent.**

$$H = -0.4\log_2 0.4 - 0.6\log_2 0.6 = 0.5288 + 0.4422 = 0.971$$

$$G = 1 - 0.4^2 - 0.6^2 = 1 - 0.16 - 0.36 = 0.48$$

**Step 2. Children.**

| Child | Cancelled | Kept | Entropy | Gini |
|---|---:|---:|---:|---:|
| No deposit | 4 | 1 | $-0.8\log_2 0.8 - 0.2\log_2 0.2 = 0.722$ | $1 - 0.64 - 0.04 = 0.32$ |
| Deposit | 0 | 5 | 0 | 0 |

**Step 3. Weighted average.** Entropy: $\frac{5}{10}(0.722) + \frac{5}{10}(0) = 0.361$. Gini: $\frac{5}{10}(0.32) = 0.16$.

**Step 4. Gain.** $IG = 0.971 - 0.361 = 0.610$. The Gini decrease is $0.48 - 0.16 = 0.32$.

**Interpretation.** The deposit question removes about 63% of the uncertainty. The same calculation for season gives only 0.020 and for booking time 0.125, so the tree asks about the deposit first.

### Example 2: one round of AdaBoost

Ten customers, each with weight 0.1. The best stump gets 2 of them wrong.

1. **Error:** $\varepsilon = 0.1 + 0.1 = 0.2$
2. **Vote:** $\alpha = \frac{1}{2}\ln(0.8/0.2) = \frac{1}{2}\ln 4 = 0.693$
3. **Correct rows:** $0.1 \times e^{-0.693} = 0.05$. **Wrong rows:** $0.1 \times e^{0.693} = 0.2$
4. **Sum:** $8(0.05) + 2(0.2) = 0.8$
5. **New weights:** $0.05/0.8 = 0.0625$ for correct rows, $0.2/0.8 = 0.25$ for wrong rows

**Interpretation.** Each mistake now counts four times as much as a correct row. The two mistakes hold half of the total weight, so the next stump must deal with them.

![Ten customers with marker size showing the AdaBoost weight before each round](visualizations/adaboost_weights.png)

*[Notebook 3](notebooks/03_boosting_and_xgboost.ipynb). Three weak questions together classify all ten customers correctly.*

### Example 3: two rounds of gradient boosting

Five houses, learning rate $\eta = 0.5$, one split per tree. Start with the mean price, 140 lakh.

| Land (aana) | Price $y$ | $F_0$ | Residual $r_1$ | Tree $h_1$ | $F_1 = F_0 + 0.5h_1$ | Residual $r_2$ | Tree $h_2$ | $F_2$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 70 | 140 | -70 | -40 | 120 | -50 | -35 | 102.5 |
| 3 | 100 | 140 | -40 | -40 | 120 | -20 | -35 | 102.5 |
| 4 | 130 | 140 | -10 | -40 | 120 | 10 | 23.33 | 131.67 |
| 6 | 180 | 140 | 40 | 60 | 170 | 10 | 23.33 | 181.67 |
| 8 | 220 | 140 | 80 | 60 | 170 | 50 | 23.33 | 181.67 |

- **Tree 1** splits at 5 aana. The left leaf is $(-70-40-10)/3 = -40$. The right leaf is $(40+80)/2 = 60$.
- **Tree 2** splits at 3.5 aana. The left leaf is $(-50-20)/2 = -35$. The right leaf is $(10+10+50)/3 = 23.33$.
- **Mean squared error:** 2920 at the start, 1120 after round 1, 507.5 after round 2.

**Interpretation.** Each small tree removes part of the error. The second tree split at a different place, because the first tree had changed what was left to explain.

### Example 4: a cautious XGBoost leaf

In round 1 the left leaf has residuals -70, -40 and -10. The gradient of $\frac{1}{2}(y-F)^2$ is $F - y$, so $G = 70 + 40 + 10 = 120$ and $H = 3$. With $\lambda = 0$: $w^{*} = -120/3 = -40$. With $\lambda = 1$: $w^{*} = -120/4 = -30$.

**Interpretation.** Three houses are weak evidence, so regularization pulls the leaf towards 0. With 300 houses, adding 1 to $H$ would change almost nothing.

## 9. Algorithm explanation

### 9.1 Decision tree (CART)

1. Put all rows in the root.
2. For every feature and threshold, calculate the weighted impurity of the two children.
3. Keep the split with the largest gain.
4. Repeat in each child until it is pure, too small or too deep.
5. Optionally, prune.

**Use it** when people must follow the rule by hand. **Avoid it** when you need the best accuracy or a stable explanation.

### 9.2 Bagging and random forest

1. Draw a bootstrap sample of the rows.
2. Grow a deep tree. In a random forest, each split may use only a random subset of the columns (often $\sqrt{d}$ of $d$ columns for classification).
3. Repeat for $B$ trees.
4. Average the predicted probabilities, take a vote, or for regression average the numbers.

**Main settings:** number of trees (more is safer, but slower), `max_features`, `min_samples_leaf`. **Use a random forest** as a strong first model that needs little tuning.

### 9.3 AdaBoost

1. Give all rows the same weight.
2. Train a stump on the weighted rows.
3. Give the stump a vote that depends on its error.
4. Raise the weights of the wrong rows and lower the others.
5. Repeat. Predict with the weighted vote.

**Watch out for** wrong labels and outliers. They are "wrong" in every round, so their weights keep growing.

### 9.4 Gradient boosting

1. Start with a constant, for example the mean.
2. Calculate the residuals (the negative gradients).
3. Fit a small tree to them.
4. Add the tree, multiplied by the learning rate.
5. Repeat, and stop when the validation loss stops improving.

![Training and validation loss against number of trees for three learning rates](visualizations/learning_rate.png)

*Notebook 3, `telco_churn`. With learning rate 0.5 the best point came after 12 trees, and the validation loss then climbed. With 0.03 it came after 160 trees and stayed almost flat.*

### 9.5 XGBoost

It follows the same steps as 9.4, with four additions:

- It uses first **and** second derivatives of the loss to choose splits and leaf values.
- It penalizes large leaf values ($\lambda$) and extra leaves ($\gamma$).
- It learns which side of a split missing values should go to.
- It samples rows and columns, and searches for splits in parallel.

**Main settings:** `learning_rate`, `n_estimators` with early stopping, `max_depth` (often 3 to 8), `subsample`, `colsample_bytree`.

### 9.6 Comparing the methods

All figures are from [notebook 3](notebooks/03_boosting_and_xgboost.ipynb): 1,409 test customers from `telco_churn` (IBM's sample about a **fictional** company), decision threshold 0.5. Training time is for one processor core on our computer, so yours will differ.

| Method | Accuracy | Precision | Recall | ROC-AUC | Training time (s) |
|---|---:|---:|---:|---:|---:|
| Always "stays" (baseline) | 0.735 | 0.000 | 0.000 | 0.500 | 0.03 |
| Logistic regression | 0.806 | 0.658 | 0.561 | 0.842 | 0.05 |
| Single deep tree | 0.725 | 0.481 | 0.484 | 0.648 | 0.05 |
| Single tree, depth 5 | 0.798 | 0.635 | 0.567 | 0.830 | 0.05 |
| Bagging, 200 trees | 0.779 | 0.600 | 0.497 | 0.817 | 3.58 |
| Random forest, 300 trees | 0.796 | 0.647 | 0.511 | 0.841 | 1.18 |
| AdaBoost, 200 stumps | 0.800 | 0.650 | 0.532 | 0.846 | 1.00 |
| Gradient boosting | 0.810 | 0.682 | 0.532 | 0.847 | 0.90 |
| XGBoost | 0.807 | 0.671 | 0.535 | 0.848 | 0.13 |

| Method | Interpretability | Computation and memory | Scalability | Main limitations | Suitable use cases |
|---|---|---|---|---|---|
| **Single small tree** | High: one page of rules | Very low | Good | Unstable, less accurate | Paper guides, quick triage, explaining data |
| **Bagging** | Low | High: many deep trees | Good, trees train in parallel | Trees stay similar | Steadying an unstable model |
| **Random forest** | Low, importance only | High memory for many trees | Good, trees train in parallel | Large model, slower predictions | Strong first model with little tuning |
| **AdaBoost** | Low to medium with stumps | Low per tree, but in sequence | Limited | Sensitive to wrong labels | Clean, two-class problems |
| **Gradient boosting** | Low | Medium, in sequence | Limited in the classic version | Can overfit, more settings | Best accuracy on small and medium tables |
| **XGBoost** | Low | Medium, highly optimized | Very good, also on several machines | Many settings to tune | Large tables, ranking, risk scoring |
| **Logistic regression** | High: one weight per feature | Very low | Very good | Misses interactions unless you add them | Regulated decisions, a baseline |

## 10. Algorithm pseudocode

```text
GROW-TREE(rows, depth)
    if rows are pure, or depth = max_depth, or rows are too few
        return leaf(most common class, or mean of y)
    for each feature j and each threshold t
        gain[j, t] <- impurity(rows) - weighted impurity of the two children
    (j, t) <- the split with the largest gain
    if gain[j, t] = 0: return leaf
    return node(j, t, GROW-TREE(rows with x_j <= t, depth + 1),
                      GROW-TREE(rows with x_j > t, depth + 1))

RANDOM-FOREST(X, y, B)
    for b = 1 to B
        sample <- n rows of (X, y) drawn with replacement
        tree[b] <- GROW-TREE(sample), trying only a random subset of features at each split
    return the average (or majority vote) of tree[1..B]

ADABOOST(X, y in {-1, +1}, M)
    w_i <- 1/n for every row
    for m = 1 to M
        h_m <- stump with the lowest weighted error e_m
        a_m <- 0.5 * ln((1 - e_m) / e_m)
        w_i <- w_i * exp(-a_m * y_i * h_m(x_i)), then divide by the sum
    return sign(a_1 h_1(x) + ... + a_M h_M(x))

GRADIENT-BOOSTING(X, y, M, rate)
    F <- mean of y
    for m = 1 to M
        r_i <- y_i - F(x_i)                      (negative gradient of squared error)
        h_m <- small regression tree fitted to (X, r)
        F <- F + rate * h_m
    return F
```

## 11. Python implementation

The heart of gradient boosting is a loop of three lines:

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

land = np.array([[2], [3], [4], [6], [8]])
price = np.array([70, 100, 130, 180, 220])

prediction = np.full(5, price.mean())
for _ in range(2):
    residual = price - prediction
    tree = DecisionTreeRegressor(max_depth=1).fit(land, residual)
    prediction = prediction + 0.5 * tree.predict(land)
print(prediction.round(2))  # [102.5  102.5  131.67 181.67 181.67]
```

In real work, use the libraries:

```python
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

forest = RandomForestClassifier(300, min_samples_leaf=5, oob_score=True, random_state=42)
booster = XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=3,
                        early_stopping_rounds=40, eval_metric="logloss")
# booster.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
```

Readable versions of every method are in [trees.py](../src/dmml/scratch/trees.py).

## 12. Visual illustrations

![A drawn decision tree of depth 3 for hotel bookings](visualizations/hotel_tree.png)

*A tree of depth 3 on `hotel_bookings` (synthetic). Go left when the answer is yes. The riskiest leaf is on the far right: no deposit, booked more than three days ahead, and at least one earlier cancellation.*

![Decision areas of one deep tree, bagged trees and a random forest](visualizations/bagging_boundaries.png)

*One deep tree draws strips around single points. Averaging removes most of them.*

![Test ROC-AUC against the number of trees for bagging and random forest](visualizations/forest_size.png)

*More trees help at first, then the curve goes flat. In a forest, extra trees cost time but do not cause overfitting here.*

## 13. Real-world case study: keeping telecom customers

| Step | Answer |
|---|---|
| **Problem** | A telecom company can phone only some customers each month. Whom should it phone? |
| **Why it matters** | A customer who leaves takes future income away, and the calling team is small |
| **Target** | `Churn` (yes or no), so this is classification. Ranking matters more than the yes/no answer. |
| **Data** | IBM's Telco sample: 7,043 customers of a fictional company, 26.5% churn |
| **Suitable algorithms** | Logistic regression as a readable baseline, random forest and XGBoost as challengers |
| **Result** | Phoning the 20% with the highest XGBoost scores reaches 52% of the leavers. Logistic regression reaches 50%. Phoning at random reaches about 20%. |
| **Is the winner clear?** | No. The difference in AUC between XGBoost and logistic regression was 0.006, with a 95% interval from -0.001 to 0.013. |
| **Limitations** | One snapshot in time, a fictional company, and no record of who was phoned before |
| **Ethical risk** | Discounts go to people who seem ready to leave, while loyal customers pay more. In the solutions, senior citizens were also flagged by mistake more often. |
| **Commercial risk** | The model finds people who will leave, not people who will **stay because of a call**. Some calls may even remind customers to leave. |
| **Deployment** | Start with the simpler model, keep a random group that is *not* phoned, and measure the difference |

![Test ROC-AUC and training time for eight models on churn data](visualizations/model_comparison.png)

## 14. Dataset explanation

| Dataset | Kind | Rows | Used for |
|---|---|---:|---|
| `hotel_bookings` | **Synthetic** | 3,000 | Growing, reading and pruning trees |
| `kathmandu_property` | **Synthetic** | 1,500 | Regression trees |
| `nepal_loans` | **Synthetic** | 4,000 | Bagging, random forest, importance |
| `telco_churn` | **Fictional sample** published by IBM | 7,043 | Boosting and the full comparison |

Results on synthetic or fictional data show how methods behave. They are **not** facts about Nepal or about real customers. Sources and licences are in the [dataset catalogue](../docs/dataset-catalog.md).

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md).

## 16. Expected learning outcomes

After the workshop you should have calculated a split by hand, pruned a tree, trained four kinds of ensemble, and filled in a comparison table with evidence for a recommendation.

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| Letting a single tree grow without limits | It memorizes noise | Limit the depth or prune, and choose with cross-validation |
| Trusting impurity importance | It favours columns with many values | Check permutation importance on unseen data |
| Leaving ID columns in the table | Trees find lucky splits in them | Remove IDs before training |
| Using the test set for early stopping | The test score becomes too optimistic | Use a separate validation set |
| Saying "XGBoost is best" from one split | The gap may be luck | Report an interval or repeated cross-validation |
| Scaling features "because models need it" | Trees do not need it | Scale only for models that do |
| Reading importance as cause | A model finds association | Run an experiment to test a cause |

## 18. Limitations

- **Trees cannot extrapolate.** If prices rise above everything in the training data, a tree-based model will not follow.
- **Smooth trends are awkward.** In the solutions, plain linear regression beat a tuned regression tree on synthetic house prices.
- **Ensembles are hard to explain.** A regulator or customer may need a reason that 300 trees cannot give directly. Week 11 covers SHAP and LIME.
- **Predicted probabilities may be badly calibrated.** "70%" may not mean 7 in 10. Check before you use the numbers as money.
- **Small tables give unstable winners.** The best model can change with the split.

## 19. Critical discussion

**Are ensembles worth the loss of explanation?** On the churn table, XGBoost beat a single deep tree by a wide margin and logistic regression by almost nothing. This is evidence from one table, not a law. Grinsztajn, Oyallon and Varoquaux (2022) compared many medium-sized tables and found tree ensembles ahead of the deep learning models they tested. They did not show that ensembles always beat simple linear models. So the honest process is to **start simple and make complexity earn its place**.

**Assumptions.** A tree assumes little about the shape of the relationship. It still assumes that the future looks like the training data. Bootstrap sampling treats rows as independent. If one customer appears in several rows, or rows follow time, out-of-bag scores become too optimistic.

**Data quality and leakage.** Flexible models are very good at finding leaks. A column such as "date of cancellation call" would give a near-perfect churn model that is useless in practice, because it is known only after the event. A surprisingly high score is a reason to investigate, not to celebrate.

**Bias and fairness.** Removing a protected column is not enough, because trees combine other columns into a **proxy**: province, employment type and loan purpose together may reveal a group. If past lending was unfair, a more accurate model copies that unfairness more accurately. Compare error rates between groups before deployment. When base rates differ, an imperfect model cannot in general satisfy every fairness measure at once (Chouldechova, 2017), so the choice must be argued in public terms.

**Misreading importance.** Strobl et al. (2007) showed that forest importance can favour uninformative variables simply because they have more categories. In a bank, that could mean defending "application number" as a risk factor. Any importance chart in a report should name the method, the data it was measured on, and its known bias.

**Privacy and scale.** Deep trees can isolate single people in a leaf, so a published model may reveal facts about individuals in small groups. Larger leaves help both privacy and generalization. On cost, a forest of hundreds of deep trees may be too slow or too large for a phone app or a branch with a weak connection.

**Commercial risk.** Many boosted models are tuned once and then left alone. Prices, competitors and customers change. Budget for monitoring and retraining, and agree in advance what drop in performance will switch the model off.

*For discussion:* a lender's XGBoost model has an AUC 0.01 higher than its logistic regression. The regulator asks for reasons for each refusal. Which model would you defend, and what evidence would you bring?

## 20. Summary

- A tree asks the question with the largest fall in impurity, then repeats.
- Deep trees have low bias and high variance. Pruning trades one for the other.
- Bagging and random forests average many deep trees to cut variance. Out-of-bag rows give a free test.
- Boosting adds small trees one after another, and each corrects what is left. It can overfit, so use early stopping.
- XGBoost adds regularization, missing-value handling and speed.
- Impurity importance favours columns with many values. Check with permutation importance.
- Compare with a simple baseline and an interval before you choose the complex model.

## 21. Further reading

- Géron (2019), chapter 6, *Decision Trees*, and chapter 7, *Ensemble Learning and Random Forests*. **[Core]**
- Zaki and Meira (2020), chapter 19, *Decision Tree Classifier*, and chapter 22, *Classification Assessment*. **[Core]**
- Breiman, L. (1996) 'Bagging predictors', *Machine Learning*, 24, pp. 123-140.
- Breiman, L. (2001) 'Random forests', *Machine Learning*, 45, pp. 5-32.
- Chen, T. and Guestrin, C. (2016) 'XGBoost: a scalable tree boosting system', *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 785-794.
- Chouldechova, A. (2017) 'Fair prediction with disparate impact: a study of bias in recidivism prediction instruments', *Big Data*, 5(2), pp. 153-163.
- Freund, Y. and Schapire, R. E. (1997) 'A decision-theoretic generalization of on-line learning and an application to boosting', *Journal of Computer and System Sciences*, 55(1), pp. 119-139.
- Friedman, J. H. (2001) 'Greedy function approximation: a gradient boosting machine', *The Annals of Statistics*, 29(5), pp. 1189-1232.
- Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022) 'Why do tree-based models still outperform deep learning on typical tabular data?', *Advances in Neural Information Processing Systems 35*, Datasets and Benchmarks Track.
- Strobl, C., Boulesteix, A.-L., Zeileis, A. and Hothorn, T. (2007) 'Bias in random forest variable importance measures: illustrations, sources and a solution', *BMC Bioinformatics*, 8, article 25.

Full details are in [references](../docs/references.md). Formulas are collected in the [formula reference](../resources/formula-reference.md).

## 22. Self-assessment questions

1. A node holds 6 defaults and 2 repaid loans. Calculate its entropy and Gini impurity.
2. Why does a tree not need scaled features?
3. Why does adding more trees rarely harm a random forest, but may harm a boosted model?
4. What are out-of-bag rows, and why are they useful?
5. In AdaBoost, a stump has a weighted error of 0.5. What is its vote, and what does that mean?
6. A random number appears high in an impurity importance chart. Explain why.
7. Your XGBoost model has an AUC 0.006 above logistic regression on one test set. What do you report?

<details>
<summary>Check your answers</summary>

1. Shares 0.75 and 0.25. Entropy: $0.311 + 0.5 = 0.811$. Gini: $1 - 0.5625 - 0.0625 = 0.375$.
2. A split only compares values of one feature with a threshold. Changing the unit moves the threshold but not the groups.
3. Forest trees are independent and averaged, so extra trees only steady the average. Boosted trees keep correcting errors, and in the end they correct noise.
4. The rows that a tree's bootstrap sample missed, about 37%. The tree has not seen them, so they give an almost free estimate of the error on new data.
5. $\frac{1}{2}\ln(0.5/0.5) = 0$. The stump is no better than guessing, so it gets no vote.
6. A column with many different values offers many possible splits. Some of them match noise in the training data by luck, and impurity importance counts those gains.
7. Report both scores with an interval for the difference. If the interval includes 0, say that there is no clear winner, and let explanation, cost and stability decide.

</details>
