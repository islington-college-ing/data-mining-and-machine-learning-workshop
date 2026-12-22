# Week 11 lecture notes: State of the art and real-world applications

[Week 11 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Comparison](#96-comparing-the-methods) · [Case study](#13-real-world-case-study-a-lender-wants-a-better-credit-model) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Explain transfer learning, AutoML, stacking and generative AI, and say when each one is worth its cost. (LO5)
- Explain one prediction with SHAP and LIME, and describe what an explanation cannot tell you. (LO4, LO5)
- Measure fairness between groups, and show why fairness measures can conflict. (LO4, LO6)
- Choose a decision threshold from costs for fraud and predictive maintenance. (LO3, LO6)
- Build and evaluate a simple recommender and a sentiment model. (LO3, LO4)
- Plan deployment with monitoring, drift checks and a model card, and judge the commercial risk. (LO6)

## 2. Introduction

In Weeks 1 to 10 you built models. This week asks a harder question: **should anyone use them?**

The **state of the art** means the best methods known today. It includes networks trained by somebody else, programs that choose models for you, and tools that write code. It also includes better ways to look inside a model and to check whom it harms.

New does not mean suitable. In three of this week's experiments a plain logistic regression was as good as the advanced method. Knowing when that happens is a Master's-level skill.

## 3. Why the topic matters

- **People are affected.** Models help to decide on loans, medical tests and frozen accounts. The person affected deserves a reason.
- **Mistakes grow with scale.** One bad loan officer affects hundreds of people. One bad model affects everybody on the same day.
- **Most of the work starts after the model is trained.** The world changes, and a model that nobody watches gets worse in silence.
- **Employers expect it.** They want someone who can use the new tools and can also say "not here".

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Transfer learning** | Reusing what a model learned on one task for another task | Clothes network reused for shoes |
| **Fine-tuning** | Continuing to train a reused network gently | Learning rate of 0.00001 |
| **AutoML** | A program that searches for the model and its settings | Successive halving |
| **Stacking** | A second model learns how to combine several first models | Logistic regression on top of three models |
| **Interpretable model** | A model that people can read directly | A scorecard, a small tree |
| **Post-hoc explanation** | A description made afterwards for a model that people cannot read | SHAP chart |
| **Protected attribute** | A fact that should not lead to worse treatment | Sex, caste, religion, age |
| **Drift** | A change in the data or in the rules behind it, after training | A new refund policy |
| **Model card** | A short public description of a model and its limits | One page with results per group |
| **Cold start** | Nothing is known yet about a user or a product | A new customer |
| **Hallucination** | Confident output of a generative model that is false | A package that does not exist |

## 5. Theoretical explanation

### 5.1 Transfer learning

**Plain language.** Take a network trained on a large task. Keep the early layers, which find general shapes. Replace the last layer and train only that part on your small dataset.

**Analogy.** A person who can ride a bicycle learns to ride a motorbike faster, because balance transfers. The gears must be learned new.

```mermaid
flowchart LR
    subgraph OLD["Old task: many labels"]
        A["Pictures"] --> B["Early layers:<br/>edges, textures"] --> C["Old head:<br/>5 old classes"]
    end
    subgraph NEW["New task: few labels"]
        D["New pictures"] --> E["Same early layers,<br/>frozen"] --> F["New head:<br/>trained now"]
    end
    B -. "copy the weights" .-> E
```

It works when the two tasks share low-level structure. It can also harm. If the tasks are not related, the reused features may be worse than starting without them. This is **negative transfer** (Pan and Yang, 2010).

### 5.2 AutoML

**Plain language.** You describe the search space: which models, which settings. A program tries many combinations and returns the best one by cross-validation.

**Analogy.** A cooking contest with many cooks. Everyone gets a small budget first. Only the best third continue with more ingredients. This is **successive halving**, although we keep a third and not a half.

Real AutoML systems also reuse experience from earlier datasets and combine the winners into an ensemble (Feurer and others, 2015). None of them can ask whether a column is available in time, whether the target is right, or what a mistake costs.

### 5.3 Advanced ensembles: voting and stacking

- **Voting** averages the probabilities of several models, with equal weight.
- **Stacking** trains a small **meta-learner** on the predictions of the base models (Wolpert, 1992).

**Analogy.** Voting is a committee where every member has one vote. Stacking is a chairperson who has learned from experience whom to believe.

The meta-learner must be trained on **out-of-fold** predictions. If it sees predictions for rows that a base model trained on, it learns to trust whichever model memorizes best.

### 5.4 Explainable AI

There are two different goals, and people often mix them up:

- An **interpretable model** is simple enough to read. The explanation **is** the model.
- A **post-hoc explanation** is a second, simpler description of a complex model. It can be incomplete or wrong.

| Tool | Question it answers | Works on |
|---|---|---|
| Impurity importance | What did the trees use while training? | Tree models |
| Permutation importance | How much worse is the score without this column? | Any model, overall |
| Partial dependence | In which direction does the prediction move on average? | Any model, overall |
| SHAP | How is this one prediction shared out among the features? | Any model, one row |
| LIME | Which simple model behaves like this one near this row? | Any model, one row |

![Impurity importance and permutation importance of the same forest](visualizations/importance_two_ways.png)

*[Notebook 1](notebooks/01_explainability_and_fairness.ipynb), German credit data (real). Both methods agree on the first feature. They disagree about `amount`: it was used often in training, but the test score hardly needs it.*

### 5.5 Responsible AI: fairness, bias and privacy

**Bias** can enter at every step: who is in the data, how the label was made, which features stand in for a protected attribute, and how people use the output. Obermeyer and others (2019) studied a health algorithm that predicted **cost** as a sign of need. Less money had been spent on Black patients, so at the same score they were sicker. The software worked as designed. The **target** was wrong.

**Privacy** means that people keep control over facts about them. Three working rules: collect only what the task needs, use it only for the purpose that people agreed to, and delete it when the purpose ends. Nepal's Individual Privacy Act, 2018 (2075) covers personal information. Ask for legal advice in a real project.

### 5.6 Generative AI in the machine learning workflow

A **large language model (LLM)** predicts the next piece of text. This makes it useful for writing code, tests, labels and documents. It also means that it produces **likely** text, not checked text.

| Use | Main risk | Habit that protects you |
|---|---|---|
| Writing pipeline code | Code that runs and leaks (test data used in training) | Run it on shuffled labels. The score must fall to chance. |
| Suggesting packages | A package that does not exist, or that an attacker has published under that name | Check the official documentation before you install |
| Explaining an error | You paste customer rows into a public tool | Send only invented or fully anonymous examples |
| Labelling text | Hidden, systematic label errors | Have people label a random sample and compare |
| Creating synthetic data | Copies of real people, or old bias in new rows | Search for near-copies. Test on real data. |
| Drafting a report | False numbers and false references | Trace every number to a cell and every source to a page |
| Reusing generated code | Unclear origin and licence | Follow your employer's policy, and keep a record |

The risks have been measured. Pearce and others (2022) asked a coding assistant for 1,689 programs in security-sensitive situations, and about 40% had weaknesses. Spracklen and others (2025) generated 576,000 code samples. The average share of packages that did not exist was at least 5.2% for commercial models and 21.7% for open-source models. These figures belong to the tools that were tested then, and will differ for others.

**The rule:** you are the author. If you cannot explain a line, do not submit it.

### 5.7 Fraud detection and predictive maintenance

Both look for rare and costly events, so both need precision-recall curves, costs and patience. Labels arrive late, and the behaviour changes. Supervised models find what has been labelled. **Anomaly detection**, such as Isolation Forest (Liu, Ting and Zhou, 2008), finds what is unusual. Unusual is not the same as bad.

![ROC and precision-recall curves for the same fraud model](visualizations/fraud_roc_vs_pr.png)

*[Notebook 2](notebooks/02_fraud_and_predictive_maintenance.ipynb), synthetic wallet data. One model, two stories. The ROC curve looks almost perfect. The precision-recall curve shows how fast precision drops once about 80% of the fraud is caught.*

### 5.8 Recommendation systems

- **Popularity:** the same list for everybody. It is the baseline.
- **Item-item similarity:** products are similar when the same people like them.
- **Matrix factorization:** learns a few hidden numbers for each user and each product.
- **Content-based:** uses facts about the product. It helps with a cold start.

### 5.9 Healthcare, financial risk and sentiment

- **Healthcare prediction:** the miss is usually worse than the false alarm, so thresholds are low. A result from one hospital must be tested at another. See the [healthcare case](../capstone-projects/nepal-case-studies/03-healthcare-risk.md), which uses real but not Nepali data.
- **Financial risk:** probabilities must be calibrated, refusals must be explained, and the people who were refused never appear in the data. See the [loan case](../capstone-projects/nepal-case-studies/01-loan-default.md).
- **Sentiment analysis:** simple word weights go a long way, but they do not understand negation or sarcasm. See the [sentiment case](../capstone-projects/global-case-studies/06-sentiment-analysis.md).

![The words with the largest positive and negative weights](visualizations/sentiment_word_weights.png)

*[Notebook 3](notebooks/03_recommendation_and_sentiment.ipynb), film-review sentences (real). Every weight can be read. One of the strongest "positive" words is "and", which is an accident of this dataset and not an opinion.*

### 5.10 Deployment

```mermaid
flowchart LR
    A["Train and test"] --> B["Model card<br/>and approval"] --> C["Shadow run:<br/>predict, do not act"] --> D["Small live test"] --> E["Full use"]
    E --> F["Monitor inputs,<br/>outcomes, groups, cost"]
    F -->|"alarm"| G["Stop, retrain<br/>or go back"]
    G --> A
```

- **Data drift:** the inputs change, but the link to the target stays.
- **Concept drift:** the link itself changes. The inputs may look normal.
- **Model card** (Mitchell and others, 2019): purpose, data, results for each group, limits and forbidden uses, on one or two pages.

![Lead times and cancellations in training data and in later months](visualizations/drift_three_months.png)

*[Notebook 4](notebooks/04_transfer_learning_and_automl.ipynb), synthetic bookings. Left: month B looks different and month C looks normal. Right: the model is still right in month B and badly wrong in month C. Watching only the inputs would raise the wrong alarm.*

## 6. Mathematical foundations

### 6.1 Shapley values

$$\phi_i = \sum_{S \subseteq F \setminus \lbrace i \rbrace} \frac{|S|! (|F|-|S|-1)!}{|F|!} \big[v(S \cup \lbrace i \rbrace) - v(S)\big]$$

- $\phi_i$ (phi) is the share of the prediction given to feature $i$.
- $F$ is the set of all features and $|F|$ is how many there are.
- $S$ is a set of features that are already known, without $i$.
- $v(S)$ is the average prediction when only the features in $S$ are known.
- The fraction is the share of all orders in which exactly $S$ comes before $i$.

**Use:** to share one prediction fairly. The values always add up to the prediction minus the average prediction. SHAP (Lundberg and Lee, 2017) applies this idea to models and gives fast methods to calculate it.

### 6.2 LIME

$$\text{explanation}(x) = \arg\min_{g} \sum_{z} \pi_x(z) \big(f(z) - g(z)\big)^2 + \Omega(g)$$

- $f$ is the complex model and $x$ is the row to explain.
- $z$ is a slightly changed copy of $x$.
- $\pi_x(z)$ is a weight that is large when $z$ is close to $x$.
- $g$ is a simple model, usually linear.
- $\Omega(g)$ (omega) is a penalty for a complicated $g$.

**Use:** to get a short local reason for any model (Ribeiro, Singh and Guestrin, 2016). Report how well $g$ fits. In notebook 1 the local R-squared was only about 0.36.

### 6.3 The threshold from costs

$$t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$$

- $t^*$ is the probability above which you should act.
- $C_{FP}$ is the cost of acting when nothing was wrong.
- $C_{FN}$ is the cost of not acting when something was wrong.

It needs calibrated probabilities. Class weights and undersampling break calibration, so correct for them first (Dal Pozzolo and others, 2015).

### 6.4 Why fairness measures conflict

For each group, the error rates are tied together by arithmetic (Chouldechova, 2017):

$$\text{FPR} = \frac{p}{1-p}\cdot\frac{1-\text{PPV}}{\text{PPV}}\cdot(1-\text{FNR})$$

- $p$ is the group's true rate of the bad outcome.
- PPV (positive predictive value) is precision: the share of alarms that are right.
- FNR is the share of bad outcomes that are missed.
- FPR is the share of good people who are wrongly flagged.

If two groups differ in $p$, then equal PPV and equal FNR **force** an unequal FPR. Kleinberg, Mullainathan and Raghavan (2017) prove a related result for risk scores. No algorithm can escape it, except with perfect prediction or equal true rates.

### 6.5 Matrix factorization

$$\hat{r}_{ui} = \mu + b_u + b_i + p_u \cdot q_i$$

- $\hat{r}_{ui}$ is the predicted rating of user $u$ for item $i$, and $\mu$ is the average rating.
- $b_u$ and $b_i$ are the biases of the user and the item.
- $p_u$ and $q_i$ are short lists of learned numbers, for taste and for character.

## 7. Important formulas

| Formula | What it calculates | When to use it |
|---|---|---|
| $\text{AP} = \sum_n (R_n - R_{n-1})P_n$ | Average precision: the area under the precision-recall steps | Rare events |
| $\text{gap} = P(\hat{y}=1 \mid A) - P(\hat{y}=1 \mid B)$ | Demographic parity gap between groups A and B | To compare how often each group is approved |
| $\text{gap} = \text{TPR}_A - \text{TPR}_B$ | Equal opportunity gap, among people who deserve approval | When wrongly refusing good people is the main harm |
| $\text{PSI} = \sum_j (a_j - e_j)\ln\frac{a_j}{e_j}$ | How far a feature has moved since training | Monthly monitoring |
| $\text{precision@}k = \frac{\text{hits in the top } k}{k}$ | Quality of a list of $k$ suggestions | Recommendation, limited staff |
| $\cos(a,b) = \frac{a \cdot b}{\lVert a \rVert \lVert b \rVert}$ | Similarity of two lists, from -1 to 1 | Item-item recommendation |
| $s(x) = 2^{-E[h(x)]/c(n)}$ | Isolation Forest score: near 1 is unusual | No labels |

$R_n$ and $P_n$ are recall and precision at threshold $n$. $\hat{y}=1$ means approval. TPR is the true positive rate. $e_j$ and $a_j$ are the shares in bin $j$ at training time and now. $a \cdot b$ is the dot product and $\lVert a \rVert$ the length of a list. $h(x)$ is the number of splits that isolate $x$, $E$ is the average over trees, and $c(n)$ is the length expected for $n$ rows.

## 8. Step-by-step numerical examples

### Example 1: Shapley values for three features

A risk model has three features: income (I), late payments (L) and collateral (C). The predicted risk in percentage points, when only some features are known, is:

| Known | nothing | I | L | C | I, L | I, C | L, C | all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $v(S)$ | 30 | 22 | 48 | 26 | 36 | 20 | 40 | 32 |

**Step 1.** Write down every order and what each feature adds when it arrives.

| Order | I adds | L adds | C adds |
|---|---:|---:|---:|
| I, L, C | 22 - 30 = -8 | 36 - 22 = +14 | 32 - 36 = -4 |
| I, C, L | -8 | 32 - 20 = +12 | 20 - 22 = -2 |
| L, I, C | 36 - 48 = -12 | 48 - 30 = +18 | 32 - 36 = -4 |
| L, C, I | 32 - 40 = -8 | +18 | 40 - 48 = -8 |
| C, I, L | 20 - 26 = -6 | 32 - 20 = +12 | 26 - 30 = -4 |
| C, L, I | 32 - 40 = -8 | 40 - 26 = +14 | -4 |
| **Average** | **-8.33** | **+14.67** | **-4.33** |

**Step 2. Check.** $30 - 8.33 + 14.67 - 4.33 = 32$ (after rounding).

**Interpretation.** Late payments raise this person's risk by about 15 points. Income and collateral lower it. This describes the model. It is not a promise about what would happen if the person changed something.

### Example 2: a fraud threshold

A check costs Rs 150 and a missed fraud costs Rs 4,500. Then $t^* = \dfrac{150}{150 + 4500} = 0.032$.

A payment has a risk of 5%. Doing nothing costs $0.05 \times 4500 =$ Rs 225 on average. A wasted check costs $0.95 \times 150 =$ Rs 142.50 on average. So check it.

**Interpretation.** At this threshold most alarms are false. That is correct behaviour, because checks are cheap here.

### Example 3: two fairness measures that disagree

| | Group A | Group B |
|---|---:|---:|
| Applicants | 100 | 100 |
| Would repay | 80 | 50 |
| Approved | 72 | 45 |
| Approved **and** would repay | 72 | 45 |

- **Demographic parity:** $0.72 - 0.45 = 0.27$. This looks unfair.
- **Equal opportunity:** $72/80 = 0.90$ and $45/50 = 0.90$. The gap is 0. This looks fair.

**Interpretation.** Both numbers are right. They ask different questions. Whether 80 and 50 are fair in the first place is a question about society that no formula answers.

### Example 4: PSI

A feature had shares of 50% and 50% in two bins, and now has 70% and 30%.

$$\text{PSI} = (0.7-0.5)\ln\frac{0.7}{0.5} + (0.3-0.5)\ln\frac{0.3}{0.5} = 0.0673 + 0.1022 = 0.169$$

**Interpretation.** By a common rule of thumb, less than 0.1 is stable and more than 0.25 is a clear shift. So 0.169 is worth a look.

### Example 5: one step of matrix factorization

Let $\mu = 3.5$, $b_u = -0.2$, $b_i = 0.4$, $p_u = [1.0, -0.5]$, $q_i = [0.8, 0.2]$. The true rating is 5.

1. **Dot product:** $1.0(0.8) + (-0.5)(0.2) = 0.7$.
2. **Prediction:** $3.5 - 0.2 + 0.4 + 0.7 = 4.4$. **Error:** $5 - 4.4 = 0.6$.
3. **Update** the first taste number, with learning rate 0.1 and regularization 0.05: $1.0 + 0.1(0.6 \times 0.8 - 0.05 \times 1.0) = 1.043$.

**Interpretation.** The user's taste moves slightly towards this product. After thousands of such steps, similar users end up with similar numbers.

## 9. Algorithm explanation

### 9.1 Transfer learning

1. Choose a source model whose data is close to yours. Read its licence.
2. Remove its last layer and freeze the rest.
3. Add a new head and train it.
4. If you have enough labels, unfreeze some layers and continue with a very small learning rate.
5. **Compare with a model that uses no transfer.**

**Limitations:** negative transfer, unknown bias in the source data, large models.

### 9.2 Successive halving

1. Draw many random candidates from all model families.
2. Score each one on a small sample.
3. Keep the best third and give them three times more data. Repeat until the data is used up.

**Limitations:** a slow starter can be dropped too early, and the winning validation score is a little too good, because it is the best of many.

### 9.3 Stacking

1. For each base model, make out-of-fold predictions for all the training rows.
2. Train the meta-learner on these predictions.
3. Refit the base models on all the training rows.

**Limitations:** many models to train and maintain. Little gain when the base models make the same mistakes.

### 9.4 Isolation Forest

1. Take a random sample. Pick a random column and a random split point.
2. Repeat until each row is alone or the depth limit is reached.
3. Do this for many trees. Rows with short paths are unusual.

**Limitations:** unusual is not bad. A rare but honest customer gets a high score.

### 9.5 SHAP and LIME

SHAP shares out the exact prediction, and for trees there is a fast exact method. LIME samples copies, weights them and fits a line. **Limitations:** both describe the model and not the world. Correlated features share credit in ways that can surprise. Slack and others (2020) built biased classifiers whose LIME and SHAP explanations looked harmless.

### 9.6 Comparing the methods

The numbers are from this week's notebooks. The wallet and rating data is **synthetic**, the churn table is a **fictional sample**, and the others are real.

| Method | Accuracy or main measure | Precision and recall | Training time | Interpretability | Computing needs | Scalability | Limitations | Suitable uses |
|---|---|---|---|---|---|---|---|---|
| **Logistic regression** | Churn ROC-AUC 0.846. Fraud average precision 0.835. | Fraud at its cheapest threshold: precision 0.51, recall 0.84 | Under a second | High | Very low | Excellent | Straight-line boundary | First model for any table, regulated decisions |
| **Random forest** | German credit ROC-AUC 0.790, logistic regression 0.793. Fraud 0.808. | Fraud: 0.61 and 0.77 | Seconds | Low, needs SHAP | Low | Good | Larger, weak probabilities | Tables with interactions |
| **Stacking** | Fraud average precision 0.821 | Fraud: 0.65 and 0.81 | Highest here: 19 models | Very low | Medium | Fair | Hard to maintain | Contests, or where a tiny gain has large value |
| **Isolation Forest** | Fraud average precision 0.739 | Fraud: 0.28 and 0.77 | Seconds | Low | Low | Very good | Unusual is not bad | No labels, new kinds of attack |
| **AutoML (small)** | Churn ROC-AUC 0.843 | Not measured | 10 to 20 seconds, against less than one second for the hand-made model | Depends on the winner | Medium to high | Limited by the budget | No knowledge of the business | Quick second opinion |
| **Frozen CNN with new head** | About 0.92 accuracy with 20 labels per class, from scratch about 0.90 | Not measured | Seconds, after the old network exists | Very low | GPU helps with large networks | Good | Negative transfer | Images or text with few labels |
| **Matrix factorization** | Rating RMSE 0.791 | Precision@5 0.154, recall@5 0.325 | Seconds | Low | Low | Very good | Cold start | Many users, few ratings each |
| **Item-item cosine** | Rating RMSE 0.964 | Precision@5 0.181, recall@5 0.383 | Under a second | Medium: "similar to what you liked" | Low | Good, prepared overnight | Cold start | Shops with a stable catalogue |
| **TF-IDF and logistic regression** | Sentiment accuracy 0.782 | Not measured | Seconds | High: one weight for each word | Low | Excellent | No grammar | Large text streams, a base for LLMs |

**What the table says.** The advanced method rarely wins clearly on small tables. The 95% intervals of all the supervised fraud models overlap (see section 12). Choose by interpretability, cost and risk when accuracy is tied.

## 10. Algorithm pseudocode

```text
SUCCESSIVE-HALVING(candidates, data, first_rows, factor)
    rows <- first_rows
    repeat
        for each candidate c: score[c] <- cross-validated score on "rows" rows
        if only a few candidates remain or all data is used: return the best
        candidates <- best 1/factor of the candidates
        rows <- rows * factor

LIME(model f, row x, background data, number of copies m)
    for j = 1 to m
        keep[j] <- random yes/no for each feature
        copy    <- x where keep is yes, a random real value where it is no
        answer[j] <- f(copy)
        weight[j] <- large if most features were kept
    fit a weighted linear model: answer from keep
    return its coefficients and its R-squared

STACK-FIT(base models, meta-learner, X, y)
    for each base model b: Z[b] <- out-of-fold predictions of b on X
    fit the meta-learner on Z, y
    refit each base model on all of X, y
```

## 11. Python implementation

Exact Shapley values for a small game:

```python
import itertools
from math import factorial

import numpy as np


def shapley(v, n):
    """v takes a tuple of known feature numbers and returns the prediction."""
    phi = np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for size in range(n):
            weight = factorial(size) * factorial(n - size - 1) / factorial(n)
            for s in itertools.combinations(others, size):
                phi[i] += weight * (v(tuple(sorted((*s, i)))) - v(s))
    return phi


game = {(): 30, (0,): 22, (1,): 48, (2,): 26, (0, 1): 36, (0, 2): 20, (1, 2): 40, (0, 1, 2): 32}
print(shapley(game.get, 3).round(2))  # [-8.33 14.67 -4.33]
```

LIME, stacking, matrix factorization and successive halving are written from scratch in the notebooks. The library versions are `shap.TreeExplainer`, `sklearn.ensemble.StackingClassifier`, `sklearn.model_selection.RandomizedSearchCV` and `sklearn.ensemble.IsolationForest`.

## 12. Visual illustrations

![SHAP values over all applicants and for one applicant](visualizations/shap_overall_and_one.png)

*[Notebook 1](notebooks/01_explainability_and_fairness.ipynb), German credit data (real). Left: the average size of each feature's share. Right: one applicant, from the average risk of 30% to a predicted 65%. Notice "credit_history = repaid", which **raises** the risk. The published labels of this dataset contain errors, and SHAP helps to find such oddities.*

![Cost and fairness gaps for each threshold](visualizations/threshold_cost_fairness.png)

*The same model at every threshold. In the cheapest region for the bank, the gap between age groups is close to its widest.*

![Average precision of fraud models with bootstrap intervals](visualizations/fraud_model_intervals.png)

*[Notebook 2](notebooks/02_fraud_and_predictive_maintenance.ipynb), synthetic data. The differences between the supervised models are far smaller than the uncertainty.*

![Accuracy on five new classes with 5, 10 and 20 labels per class](visualizations/transfer_few_labels.png)

*[Notebook 4](notebooks/04_transfer_learning_and_automl.ipynb), Fashion-MNIST (real). Transfer leads, but the small dots show how much depends on which pictures were labelled.*

![Precision at five for five recommenders](visualizations/recommender_comparison.png)

*[Notebook 3](notebooks/03_recommendation_and_sentiment.ipynb), synthetic ratings. The item-item method makes the best list although its rating error is the worst of the three rating predictors.*

## 13. Real-world case study: a lender wants a better credit model

| Step | Answer |
|---|---|
| **Problem** | A lender wants to approve more good customers without more losses |
| **Why it matters** | A refusal can stop a business or a course of study. A bad loan can ruin a family. |
| **Data** | German credit, 1,000 real loans from 1973 to 1975. Bad loans were over-sampled, so 30% is not a true default rate. |
| **Candidate models** | Logistic regression and random forest: test ROC-AUC 0.793 and 0.790 |
| **Choice** | Logistic regression. It is as good, and every refusal can be explained. |
| **Threshold** | The dataset gives costs of 5 for a bad loan and 1 for a refused good one. The cheapest limits were between about 0.15 and 0.30. |
| **Fairness check** | At a limit of 0.4, people of 25 or under were approved 13 percentage points less often, although age was not in the model |
| **Label problem** | A check by sex is **not possible**. The code for "female" also covers single men (Grömping, 2019). |
| **Commercial risk** | A model from another country and another time says nothing about today's customers |
| **Deployment** | A shadow run for three months, human review of refusals, a monthly report per age group, a named owner |

Sixteen more cases are in the [Nepal](../capstone-projects/nepal-case-studies/README.md) and [global](../capstone-projects/global-case-studies/README.md) collections.

## 14. Dataset explanation

| Dataset | Kind | Rows | Used for |
|---|---|---:|---|
| `german_credit` | **Real**, with known label errors | 1,000 | Explanations and fairness |
| `wallet_transactions` | **Synthetic** | 20,000 | Fraud, stacking |
| `hydropower_sensors` | **Synthetic** | 6,000 | Predictive maintenance |
| `product_ratings` | **Synthetic** | 4,349 | Recommendation |
| `movie_sentences` | **Real** | 10,662 | Sentiment |
| `fashion_mnist` | **Real** | 70,000, of which we use 24,000 | Transfer learning |
| `telco_churn` | **Fictional sample** by IBM | 7,043 | AutoML |
| `hotel_bookings` | **Synthetic** | 3,000 | Drift |

Sources and licences are in the [dataset catalogue](../docs/dataset-catalog.md).

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md). The case studies are good practice for coursework.

## 16. Expected learning outcomes

After the workshop you should have an explained credit decision, a fairness report with a warning about its labels, a fraud threshold in rupees, a recommender that beats popularity, and a one-page model card.

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| Reading SHAP as cause and effect | It describes the model, not the world | Say "the model uses". For causes, run an experiment. |
| Removing the protected column and calling it fair | Other columns stand in for it | Keep it for auditing and measure the gap |
| Trusting group labels without checking | A neat number from a broken label | Find out how the label was made |
| Using 0.5 as the threshold | It ignores costs | Derive the threshold from costs |
| Class weights and cost formulas together | Weights break the probabilities | Use one of them, or recalibrate |
| Judging a recommender by RMSE | Users see a list, not a number | Use precision@k, then a live test |
| Reporting AutoML without a simple baseline | You cannot see what the search added | Put a hand-made model in the same table |
| Running generated code without a test | Leakage gives beautiful numbers | Use the shuffled-label test |
| Watching only the inputs after launch | Concept drift is invisible there | Watch outcomes too |

## 18. Limitations

- **Our datasets are small or synthetic.** Large pretrained models show their strength on large image and text problems, which do not fit in a two-hour class.
- **The state of the art changes quickly.** Check the date of every claim, this page included.
- **Explanations are partial.** A correct explanation of an unfair model is still an explanation of an unfair model.
- **Fairness measures cover only groups that someone recorded.** People who belong to two groups at once, or to none, can be missed.

## 19. Critical discussion

**Should we explain black boxes at all?** Rudin (2019) argues that for high-stakes decisions we should use interpretable models from the start, because an explanation that is always right would make the original model unnecessary. Our German credit result supports this: the forest was not better than logistic regression. The argument is weaker for images and language, where simple models are far behind. A second objection is that simple does not mean fair. A scorecard with a wrong target is perfectly readable and still harmful.

**Whose fairness?** When true rates differ, measures conflict by arithmetic (section 6.4). In notebook 1 we forced equal opportunity by giving young people a separate threshold. The gap closed, the average cost rose from 0.776 to 0.807, and fewer approved young people repaid. Such a rule may also break the law, because it treats people differently by age. Choosing the measure is a decision about values. It belongs to accountable people who hear those affected, not to the person who writes the code.

**Measurement before mathematics.** Many papers used the German credit data to study fairness between women and men. Grömping (2019) showed that sex cannot be recovered from the published code. Clever methods were applied to a column that does not mean what it says. Leakage is a similar quiet failure: Kapoor and Narayanan (2023) found it in 17 fields, affecting 294 papers.

**Commercial risk: our position.** Vendors present advanced AI mainly as an accuracy gain. We take the opposite view: for most firms, the largest risks are not in the model's score.

1. **Acting on uncertain predictions at scale.** In 2021 Zillow closed its business of buying homes at prices guided by forecasts. It wrote down 304 million US dollars of inventory in one quarter, said that forecasting house prices had proved too unpredictable, and announced a cut of about 25% of its staff (Zillow Group, 2021). The model did not have to be bad. The decision made its errors expensive.
2. **Responsibility does not move to the machine.** In *Moffatt v. Air Canada* (2024 BCCRT 149) a tribunal held the airline liable for wrong advice that its website chatbot had given to a customer. The company had argued that the chatbot was a separate entity. The tribunal did not accept it.
3. **Dependence.** A purchased model, or an outside LLM, can change its behaviour, price or terms. Ask who owns the data, how you leave, and what happens when the service stops.
4. **Hidden running costs.** Monitoring, labels, reviews and complaints continue every month. A gain of 0.01 in ROC-AUC rarely pays for them.

So the business case should include the cost of errors, the cost of running, a plan to stop, and the simple alternative. If the simple alternative is within the uncertainty, choose it.

**Scalability and data quality.** SHAP on millions of rows needs a budget. Labels made by an LLM are cheap and carry its errors into every later model. More rows do not repair a wrong target.

*For discussion:* a microfinance organization in Nepal can choose between a scorecard that approves fewer people, and a boosted model that approves more good borrowers but cannot be explained in Nepali to a farmer. What should it do, and who should decide?

## 20. Summary

- Transfer learning helps most when labels are few and tasks are related. Always compare with no transfer.
- AutoML searches settings. It does not understand the problem. Always compare with a simple model.
- Stacking needs out-of-fold predictions, and it helps only if the models make different mistakes.
- SHAP shares out a prediction exactly. LIME approximates it. Neither shows causes.
- Fairness has several measures, and they can conflict. First check that the group labels are true.
- For rare events, use precision-recall curves and choose the threshold from costs.
- After launch, watch inputs **and** outcomes, and write a model card.
- Generative AI writes drafts. You check them, and you are responsible.

## 21. Further reading

- Géron (2019), chapter 7, *Ensemble Learning and Random Forests*, for voting and stacking. **[Core]**
- Géron (2019), chapter 11, *Training Deep Neural Networks*, and chapter 14 on CNNs, for reusing pretrained layers. **[Core]**
- Zaki and Meira (2020), chapter 22, *Classification Assessment*. **[Core]**
- Breiman, L. (2001) 'Random forests', *Machine Learning*, 45(1), pp. 5-32. Source of permutation importance.
- Chouldechova, A. (2017) 'Fair prediction with disparate impact: a study of bias in recidivism prediction instruments', *Big Data*, 5(2), pp. 153-163.
- Dal Pozzolo, A., Caelen, O., Johnson, R. A. and Bontempi, G. (2015) 'Calibrating probability with undersampling for unbalanced classification', *IEEE Symposium Series on Computational Intelligence*, pp. 159-166.
- Feurer, M., Klein, A., Eggensperger, K., Springenberg, J. T., Blum, M. and Hutter, F. (2015) 'Efficient and robust automated machine learning', *Advances in Neural Information Processing Systems 28*, pp. 2962-2970.
- Friedman, J. H. (2001) 'Greedy function approximation: a gradient boosting machine', *The Annals of Statistics*, 29(5), pp. 1189-1232. Section 8.2 introduces partial dependence plots.
- Grömping, U. (2019) *South German Credit Data: Correcting a Widely Used Data Set*. Report 4/2019, Reports in Mathematics, Physics and Chemistry, Beuth University of Applied Sciences Berlin.
- Kapoor, S. and Narayanan, A. (2023) 'Leakage and the reproducibility crisis in machine-learning-based science', *Patterns*, 4(9), 100804.
- Kleinberg, J., Mullainathan, S. and Raghavan, M. (2017) 'Inherent trade-offs in the fair determination of risk scores', *8th Innovations in Theoretical Computer Science Conference*, LIPIcs 67, pp. 43:1-43:23.
- Koren, Y., Bell, R. and Volinsky, C. (2009) 'Matrix factorization techniques for recommender systems', *Computer*, 42(8), pp. 30-37.
- Liu, F. T., Ting, K. M. and Zhou, Z.-H. (2008) 'Isolation forest', *8th IEEE International Conference on Data Mining*, pp. 413-422.
- Lundberg, S. M. and Lee, S.-I. (2017) 'A unified approach to interpreting model predictions', *Advances in Neural Information Processing Systems 30*, pp. 4765-4774.
- Mitchell, M. and others (2019) 'Model cards for model reporting', *Conference on Fairness, Accountability, and Transparency*, pp. 220-229.
- Obermeyer, Z., Powers, B., Vogeli, C. and Mullainathan, S. (2019) 'Dissecting racial bias in an algorithm used to manage the health of populations', *Science*, 366(6464), pp. 447-453.
- Pan, S. J. and Yang, Q. (2010) 'A survey on transfer learning', *IEEE Transactions on Knowledge and Data Engineering*, 22(10), pp. 1345-1359.
- Pearce, H., Ahmad, B., Tan, B., Dolan-Gavitt, B. and Karri, R. (2022) 'Asleep at the keyboard? Assessing the security of GitHub Copilot's code contributions', *IEEE Symposium on Security and Privacy*, pp. 754-768.
- Ribeiro, M. T., Singh, S. and Guestrin, C. (2016) '"Why should I trust you?": explaining the predictions of any classifier', *22nd ACM SIGKDD Conference*, pp. 1135-1144.
- Rudin, C. (2019) 'Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead', *Nature Machine Intelligence*, 1(5), pp. 206-215.
- Saito, T. and Rehmsmeier, M. (2015) 'The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets', *PLoS ONE*, 10(3), e0118432.
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. and Chen, L.-C. (2018) 'MobileNetV2: inverted residuals and linear bottlenecks', *IEEE Conference on Computer Vision and Pattern Recognition*, pp. 4510-4520.
- Slack, D., Hilgard, S., Jia, E., Singh, S. and Lakkaraju, H. (2020) 'Fooling LIME and SHAP: adversarial attacks on post hoc explanation methods', *AAAI/ACM Conference on AI, Ethics, and Society*, pp. 180-186.
- Spracklen, J. and others (2025) 'We have a package for you! A comprehensive analysis of package hallucinations by code generating LLMs', *34th USENIX Security Symposium*, pp. 3687-3706.
- Wolpert, D. H. (1992) 'Stacked generalization', *Neural Networks*, 5(2), pp. 241-259.
- *Moffatt v. Air Canada*, 2024 BCCRT 149 (Civil Resolution Tribunal, British Columbia).
- Zillow Group (2021) *Q3 2021 Shareholder Letter*, filed with the US Securities and Exchange Commission on Form 8-K, 2 November 2021.

Full details are in [references](../docs/references.md).

## 22. Self-assessment questions

1. Why does a frozen network with a new head overfit less than the same network trained from scratch on 100 pictures?
2. Two features have identical values. What happens to their permutation importance, and why?
3. A SHAP value for "loan length" is +0.08. Write one correct sentence and one incorrect sentence about it.
4. Why must a stacking meta-learner be trained on out-of-fold predictions?
5. Two groups have different true default rates. Can a model that is not perfect have equal precision, equal recall and equal false positive rates in both?
6. The PSI of every feature is below 0.05, but profit falls. Name the likely problem and how to confirm it.
7. An assistant gives you code that scores 0.98 on a difficult problem. What is your first test?

<details>
<summary>Check your answers</summary>

1. Only the weights of the head are learned. There are far fewer of them, so there is less room to memorize.
2. Both look unimportant. When one is shuffled, the model still gets the information from the other.
3. Correct: "The model's prediction for this person is 8 percentage points higher because of the loan length, compared with the average." Incorrect: "A shorter loan would reduce this person's chance of default by 8 points."
4. Otherwise it sees predictions for rows that the base models have memorized, and it trusts the model that overfits most.
5. No. The identity in section 6.4 shows that equal precision and equal recall force different false positive rates when the true rates differ.
6. Concept drift. Compare recent predictions with recent real outcomes.
7. Shuffle the labels and run it again. If the score is still far from chance, information is leaking. Then check whether any feature is known only after the event.

</details>
