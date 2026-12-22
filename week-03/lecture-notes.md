# Week 3 lecture notes: Regression and predictive modelling

[Week 3 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Methods compared](#93-comparing-the-methods) · [Case study](#13-real-world-case-study-credit-scoring) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Fit a line by hand, with the normal equation and with gradient descent. (LO3, LO5)
- Choose between linear, polynomial, logistic and softmax regression for a given problem. (LO3)
- Explain cost functions, gradient descent and the effect of the learning rate. (LO1, LO5)
- Interpret coefficients and odds ratios without claiming too much. (LO4)
- Compare a model with a baseline, using MAE, RMSE, $R^2$, accuracy, precision, recall and ROC-AUC. (LO4)
- Apply these methods to credit scoring and churn, and discuss their commercial and ethical risks. (LO6)

## 2. Introduction

Week 2 gave us clean tables and safe pipelines. Now we learn from them.

**Regression** started as a method for fitting a line through points. This week uses it in two forms. **Linear regression** predicts a number, such as a price. **Logistic regression** predicts the probability of a category, such as default. They look different, but they share the same core: *multiply each feature by a weight, add everything up, and choose the weights that make the errors small.*

A neural network (Week 4) is many of these units joined together. So the time you spend here is paid back later.

## 3. Why the topic matters

- **It is the standard to beat.** If a complex model cannot beat regression, it is not worth its cost.
- **It can be explained.** Each weight has a meaning. A bank can tell an applicant which facts counted against them.
- **It teaches the whole training idea.** Model, cost, gradient, learning rate, overfitting: every later week uses these words.
- **It is easy to misuse.** A high $R^2$ or a neat coefficient can support a false story. You need to know how that happens.

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Weight** (coefficient, slope) | How much the prediction changes when one feature rises by 1 and the others stay the same | 34 lakh per aana |
| **Intercept** (bias) | The prediction when every feature is 0 | The fixed part of a taxi fare |
| **Residual** | Actual value minus predicted value | +9 lakh |
| **Loss** | How bad one prediction is | Squared error |
| **Cost** | The average loss over the training data | Mean squared error |
| **Gradient** | The slope of the cost for each weight | Which way is uphill |
| **Learning rate** ($\eta$, eta) | The size of each training step | 0.1 |
| **Convergence / divergence** | The cost settles down / grows without limit | |
| **Odds** | Chance of an event divided by the chance of no event | 0.75 / 0.25 = 3 |
| **Decision threshold** | The probability at which we act | Refuse from 0.17 |
| **Multicollinearity** | Features that carry the same information | Bedrooms and built area |
| **Extrapolation** | Predicting outside the range of the training data | A plot of 50 aana |

## 5. Theoretical explanation

### 5.1 Simple linear regression

One feature and one straight line: $\hat{y} = b + wx$.

**Analogy.** A taxi fare has a fixed charge and a price per kilometre. If you see many fares, you can work out both. Regression does this when the fares are also a little noisy.

There are many possible lines. **Least squares** picks the one with the smallest sum of squared residuals. Squaring makes positive and negative errors count equally, and makes large errors count much more.

![Two lines through the same five points, with dotted residuals; the least squares line has the smaller sum of squared errors](visualizations/least_squares_idea.png)

*From [notebook 1](notebooks/01_linear_regression.ipynb). A guess gives 5,700. The least squares line gives 360, and no other line does better.*

### 5.2 Multiple linear regression

Real prices depend on many things: $\hat{y} = b + w_1x_1 + \dots + w_dx_d$. Each weight now means "with the other features held constant". This changes how you read it. In notebook 1, one bedroom *alone* seems to add 32 lakh. With land and built area in the model, it adds nothing (-2 lakh). Extra bedrooms do not add value if the house stays the same size.

When features are strongly related, the model cannot tell which one deserves the credit. Predictions stay good, but single weights become unstable. This is **multicollinearity**.

### 5.3 Assumptions and residual checks

| Assumption | What to look for in the residual plot | If it fails |
|---|---|---|
| **Linearity** | No curve | Transform a feature, or add powers |
| **Independence** | No pattern over time or on a map | Use methods for time series or spatial data |
| **Equal spread** | The same height from left to right | Transform the target, or report the error by group |
| **Normal errors** | A roughly bell-shaped histogram | Matters for confidence intervals, less for prediction |

![Predicted against actual prices, residuals that fan out, and a histogram of residuals](visualizations/property_residuals.png)

*Synthetic house prices. $R^2$ is 0.90, yet two assumptions fail: the spread grows with price and there is a slight curve.*

### 5.4 Polynomial regression

If the relationship bends, add powers of the feature: $\hat{y} = b + w_1x + w_2x^2 + \dots$. The model is still *linear regression*, because it is linear in the **weights**.

**Analogy.** A low degree is a stiff ruler. A high degree is a soft wire that can bend through every point, including the points that are wrong.

![Three fits to 25 maize plots: a straight line, a gentle curve and a wild curve](visualizations/polynomial_fits.png)

*From [notebook 2](notebooks/02_polynomial_and_gradient_descent.ipynb), synthetic data. Degree 1 underfits, degree 2 is about right and degree 12 overfits.*

### 5.5 Gradient descent

**Analogy.** You are on a hill in fog and want the lowest point. You feel the slope under your feet, step downhill and repeat.

![Three paths on a map of the cost: small steps, good steps and steps that jump from side to side](visualizations/gradient_descent_paths.png)

The **learning rate** sets the step size. Too small, and training takes for ever. Too large, and each step jumps over the valley. If the jumps grow, training **diverges**.

Why not always use the exact formula? The normal equation needs to solve a system with one row and one column per feature, which becomes slow with many thousands of features. For logistic regression and neural networks, no such formula exists. Gradient descent needs only the slope.

### 5.6 Logistic regression

For yes-or-no targets, a straight line can predict 1.2 or -0.3, which are not probabilities. Logistic regression first calculates the same kind of score, $z$, and then squeezes it into the range 0 to 1 with the **sigmoid**.

**Analogy.** Think of scales. Each fact puts a weight on one side or the other. A strong tilt means near-certainty, and balance means 0.5.

![The sigmoid curve, and observed default rates with a straight line and a logistic curve](visualizations/sigmoid.png)

**Odds and log-odds.** The score is the natural logarithm of the odds. So adding 1 to a feature **adds** $w$ to the log-odds and **multiplies** the odds by $e^{w}$. This number is the **odds ratio**.

The **decision boundary** is where $p$ equals the threshold. For two features it is a straight line.

![Straight and curved decision boundaries on synthetic loan data](visualizations/decision_boundary.png)

*Polynomial features can bend the boundary. On these loans they add no accuracy (0.790 against 0.791).*

### 5.7 More than two classes

- **One-vs-rest:** one yes-or-no model for each class. The highest score wins. It is simple, and each model can be trained separately.
- **Softmax** (multinomial) regression: one model with a score for each class, turned into probabilities that add up to 1.

![Decision regions for three ecological belts with softmax and one-vs-rest](visualizations/multiclass.png)

*From [notebook 3](notebooks/03_logistic_regression.ipynb). Hill lies between the other two, so no single straight cut on temperature separates it. Softmax copes better.*

### 5.8 First look at the measures

**For numbers:** MAE, RMSE and $R^2$. **For categories:** accuracy, precision, recall and ROC-AUC. Formulas are in section 7, and Week 8 studies them in depth. Two rules for now:

1. **Always include a baseline.** For numbers, predict the mean. For categories, predict the most common class.
2. **Accuracy hides the type of mistake.** On real German credit data, "always good" is 70% accurate and finds no bad loan.

## 6. Mathematical foundations

### 6.1 Least squares and the normal equation

Put the features in a table $X$ with $n$ rows, and add a first column of ones for the intercept. All predictions are then $\hat{\mathbf{y}} = X\boldsymbol{\theta}$. The cost is

$$J(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2 = \frac{1}{n}\lVert X\boldsymbol{\theta}-\mathbf{y}\rVert^2$$

At the lowest point the gradient is zero:

$$\nabla J = \frac{2}{n}X^{\top}(X\boldsymbol{\theta}-\mathbf{y}) = 0 \quad\Longrightarrow\quad X^{\top}X\,\boldsymbol{\theta} = X^{\top}\mathbf{y} \quad\Longrightarrow\quad \boldsymbol{\theta} = (X^{\top}X)^{-1}X^{\top}\mathbf{y}$$

- $\boldsymbol{\theta}$ (theta) holds the intercept and all weights.
- $\mathbf{y}$ holds the true values.
- $X^{\top}$ is $X$ with rows and columns swapped.
- $\nabla J$ holds the slope of the cost for each weight.

If one feature is an exact copy or sum of others, $X^{\top}X$ has no inverse. That is multicollinearity in its extreme form.

This cost is **convex**: shaped like a bowl, with no false valleys. If features are not exact copies, there is a single best answer.

### 6.2 Where the logistic model comes from

Assume that the log-odds are linear, and solve for $p$:

$$\ln\frac{p}{1-p} = z = b+\sum_j w_jx_j \quad\Longrightarrow\quad p = \sigma(z) = \frac{1}{1+e^{-z}}$$

The probability that the model gives to the real outcome $y$ is $p$ if $y=1$ and $1-p$ if $y=0$. In one formula, that is $p^{y}(1-p)^{1-y}$. Multiply over all rows, take the logarithm, change the sign and divide by $n$. The result is the **log loss**. So making the log loss small means making the observed data as likely as possible. This is called *maximum likelihood*.

The slope of the sigmoid is $\sigma'(z) = p(1-p)$. It cancels neatly, and leaves

$$\frac{\partial J}{\partial w_j} = \frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)\,x_{ij}$$

This has the same form as in linear regression: *prediction minus truth, times input*. The log loss is also convex.

Why not squared error here? With a sigmoid it is no longer a simple bowl, and it hardly reacts when the model is very wrong and very sure.

## 7. Important formulas

| Formula | What it calculates | When to use it | Example and meaning |
|---|---|---|---|
| $w = \frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sum(x_i-\bar{x})^2}$, $b=\bar{y}-w\bar{x}$ | Best slope and intercept | One feature | $w=42$: each aana adds 42 lakh |
| $\boldsymbol{\theta}=(X^{\top}X)^{-1}X^{\top}\mathbf{y}$ | All weights at once | Up to a few thousand features | Same answer as above |
| $MSE=\frac{1}{n}\sum(y_i-\hat{y}_i)^2$ | Average squared error | Training cost for numbers | 72 (squared lakh) |
| $RMSE=\sqrt{MSE}$ | Typical error, large errors count more | Reporting, when large errors are costly | 8.49 lakh |
| $MAE=\frac{1}{n}\sum\lvert y_i-\hat{y}_i\rvert$ | Average size of an error | Reporting, easy to explain | 8 lakh |
| $R^2=1-\frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}$ | Share of variation explained | Comparing with the mean | 0.98. Can be negative on new data. |
| $w\leftarrow w-\eta\frac{\partial J}{\partial w}$ | One training step | Any smooth cost | From 0 to 2.267 |
| $p=\frac{1}{1+e^{-z}}$ | Probability from a score | Two classes | $z=-1.1$ gives 0.25 |
| $e^{w}$ | Odds ratio | To explain a logistic weight | $e^{0.7}=2.01$: the odds double |
| $-\frac{1}{n}\sum[y_i\ln p_i+(1-y_i)\ln(1-p_i)]$ | Log loss | Training cost for classes | 0.938. Always saying 0.5 gives 0.693. |
| $p_k=\frac{e^{z_k}}{\sum_j e^{z_j}}$ | Softmax | More than two classes | Scores 2, 1, 0 give 0.665, 0.245, 0.090 |
| $\frac{TP}{TP+FP}$ and $\frac{TP}{TP+FN}$ | Precision and recall | Rare or costly classes | See section 13 |

**Symbols.** $x_i$, $y_i$ and $\hat{y}_i$ are the feature, the true value and the prediction for row $i$. A bar means an average. $n$ is the number of rows. $\eta$ is the learning rate. $z_k$ is the score of class $k$. $\ln$ is the natural logarithm. $TP$, $FP$ and $FN$ count true positives, false positives and false negatives. ROC-AUC has no short formula: it is the chance that a random positive case gets a higher score than a random negative case.

## 8. Step-by-step numerical examples

### Example 1: least squares by hand

Five plots: land $x$ = 2, 3, 4, 5, 6 aana. Price $y$ = 90, 150, 170, 230, 260 lakh (invented).

**Step 1. Means.** $\bar{x}=20/5=4$ and $\bar{y}=900/5=180$.

**Step 2. Differences and products.**

| $x$ | $y$ | $x-\bar{x}$ | $y-\bar{y}$ | product | $(x-\bar{x})^2$ | $\hat{y}$ | residual |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 90 | -2 | -90 | 180 | 4 | 96 | -6 |
| 3 | 150 | -1 | -30 | 30 | 1 | 138 | 12 |
| 4 | 170 | 0 | -10 | 0 | 0 | 180 | -10 |
| 5 | 230 | 1 | 50 | 50 | 1 | 222 | 8 |
| 6 | 260 | 2 | 80 | 160 | 4 | 264 | -4 |
| | | | **Sum** | **420** | **10** | | **0** |

**Step 3. Weights.** $w=420/10=42$ and $b=180-42\times4=12$.

**Step 4. Quality.** Squared residuals: $36+144+100+64+16=360$. So $MSE=72$, $RMSE=8.49$ and $MAE=40/5=8$. Total variation: $8100+900+100+2500+6400=18000$. So $R^2=1-360/18000=0.98$.

**Check with the normal equation.** The two equations are $5b+20w=900$ and $20b+90w=4020$. Putting in $b=12$ and $w=42$ gives $60+840=900$ and $240+3780=4020$. Both hold.

**Interpretation.** Each extra aana adds about 42 lakh, and predictions miss by about 8 lakh. The intercept of 12 is not the price of "no land". No plot near 0 was seen.

### Example 2: two steps of gradient descent

Points: $x$ = 1, 2, 3 and $y$ = 3, 5, 7. The true line is $y=1+2x$. Start at $w=0$, $b=0$ with $\eta=0.1$.

| Step | Errors $\hat{y}-y$ | $\partial J/\partial w=\frac{2}{3}\sum e_ix_i$ | $\partial J/\partial b=\frac{2}{3}\sum e_i$ | New $w$ | New $b$ | Cost before the step |
|---:|---|---:|---:|---:|---:|---:|
| 1 | -3, -5, -7 | $\frac{2}{3}(-34)=-22.667$ | $\frac{2}{3}(-15)=-10$ | $0+2.267=2.267$ | $0+1=1$ | 27.667 |
| 2 | 0.267, 0.533, 0.8 | $\frac{2}{3}(3.733)=2.489$ | $\frac{2}{3}(1.6)=1.067$ | $2.267-0.249=2.018$ | $1-0.107=0.893$ | 0.332 |

After step 2 the cost is 0.005.

**Interpretation.** A negative slope means "increase this weight". The first step went slightly too far, so the signs changed and the second step came back. Steps shrink by themselves near the bottom, because the slope shrinks.

### Example 3: a logistic prediction

Suppose $z=-3+2\times\text{ratio}+0.7\times\text{late payments}$. An applicant has ratio 0.6 and one late payment.

1. $z=-3+1.2+0.7=-1.1$
2. $p=1/(1+e^{1.1})=1/4.004=0.250$
3. With a threshold of 0.5 we approve. With the Week 2 threshold of 0.167 we refuse.

**Interpretation.** The model and the applicant are the same. Only the costs changed the decision.

### Example 4: odds ratio

The same applicant with **two** late payments:

1. $z=-0.4$, so $p=1/(1+e^{0.4})=0.401$.
2. Odds before: $0.250/0.750=0.333$. Odds after: $0.401/0.599=0.670$.
3. Ratio: $0.670/0.333=2.01=e^{0.7}$.

**Interpretation.** The **odds** doubled for this applicant, and they would double for anyone. The **probability** went from 25% to 40%, which is not double. Mixing these up is one of the most common errors in reports.

### Example 5: log loss

| Applicant | $y$ | $p$ | Loss |
|---|---:|---:|---|
| A | 0 | 0.25 | $-\ln0.75=0.288$ |
| B | 1 | 0.80 | $-\ln0.80=0.223$ |
| C | 1 | 0.10 | $-\ln0.10=2.303$ |

Mean: $2.814/3=0.938$. **Interpretation.** Accuracy says 2 of 3 correct. Log loss is worse than always saying 0.5 (0.693), because of one confident mistake.

## 9. Algorithm explanation

### 9.1 Linear and polynomial regression

1. Split the data. Standardize the features, using training rows.
2. For polynomial regression, add the powers as new columns, and standardize again.
3. Solve the least squares problem, exactly or by gradient descent.
4. Compare with a baseline on data the model has not seen.
5. Plot the residuals. Go back to step 2 if you see a pattern.

Choose the degree with cross-validation. If several degrees tie, take the lowest.

### 9.2 Logistic and softmax regression

1. Standardize the features and encode the categories.
2. Start with all weights at zero. Every probability is then 0.5.
3. Calculate scores, probabilities and errors.
4. Move each weight against its gradient. Repeat until the cost stops falling.
5. Choose the threshold on validation data, from the costs of the two mistakes.

If one feature separates the classes perfectly, the weights grow without limit. Libraries avoid this with a small penalty on large weights, which scikit-learn adds by default. Week 8 explains it.

### 9.3 Comparing the methods

All numbers come from this week's executed notebooks. **Do not compare scores across columns**, because the datasets and targets differ. Compare each one with its own baseline.

| Criterion | Simple linear | Multiple linear | Polynomial (degree 2) | Logistic | Softmax (3 classes) |
|---|---|---|---|---|---|
| **Dataset** | Kathmandu property (synthetic) | The same | Maize, temperature only (synthetic) | German credit (real) | Maize belts (synthetic) |
| **Accuracy or $R^2$** | $R^2$ 0.743 | $R^2$ 0.902 | See the next row | Accuracy 0.777 | Accuracy 0.937 |
| **Error, or precision / recall** | RMSE 54.3 lakh, MAE 40.3 | RMSE 33.4 lakh, MAE 24.8 | RMSE 0.629 t/ha in cross-validation | 0.672 / 0.500, ROC-AUC 0.797 | Recall per class 0.90 to 0.97 |
| **Its baseline** | $R^2$ 0.00, RMSE 107.1 | $R^2$ 0.00, RMSE 107.1 | Straight line: 0.743 t/ha | Accuracy 0.700, recall 0 | Accuracy 0.433 |
| **Training time here** | Well under 1 s | Well under 1 s | A few seconds for all fits (not timed alone) | Under 1 s | A few seconds for all fits (not timed alone) |
| **Interpretability** | Very high | High, but watch related features | Medium: read the curve, not the weights | High, through odds ratios | Medium: one set of weights per class |
| **Computational requirements** | One pass over the data | Grows with rows × features² | Many extra columns at high degree | Repeated passes | Repeated passes × classes |
| **Scalability** | Excellent | Excellent up to thousands of features | Poor with many features | Excellent | Good |
| **Limitations** | One factor only | Only adds effects | Wild outside the data | Straight boundary | Needs clear, separate classes |
| **Suitable use cases** | First look, teaching | Prices, demand, costs | Responses with one peak | Credit, churn, medical risk | Product choice, land type |

**One-vs-rest** on the same maize test plots reached 0.900. **A log model** of house prices, with land and built area also logged, reached $R^2$ 0.924 and was the best of all. Logging the price alone fell to 0.681.

## 10. Algorithm pseudocode

```text
GRADIENT-DESCENT(X, y, learning rate eta, number of steps T, kind)
    w <- zeros, b <- 0
    repeat T times
        z <- X w + b
        if kind = linear   then p <- z,            c <- 2
        if kind = logistic then p <- sigmoid(z),   c <- 1
        e <- p - y                                 (prediction minus truth)
        w <- w - eta * c * (X-transposed e) / n
        b <- b - eta * c * mean(e)
        stop early if the cost no longer falls, or if it becomes infinite
    return w, b
```

```text
CHOOSE-DEGREE(training data, degrees)
    for each degree d
        score[d] <- average validation error over the folds
    best <- lowest score
    return the smallest d whose score is close to best
```

## 11. Python implementation

```python
import numpy as np


def gradient_descent(X, y, rate=0.1, steps=1000, logistic=False):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = X @ w + b
        if logistic:
            p = 1 / (1 + np.exp(-p))
        error = p - y
        scale = 1 if logistic else 2
        w -= rate * scale * X.T @ error / len(y)
        b -= rate * scale * error.mean()
    return w, b


X = np.array([[1.0], [2.0], [3.0]])
w, b = gradient_descent(X, np.array([3.0, 5.0, 7.0]))
print(w.round(2), round(b, 2))  # [2.] 1.0
```

The library versions, inside a pipeline:

```python
make_pipeline(StandardScaler(), LinearRegression())
make_pipeline(StandardScaler(), PolynomialFeatures(2), LinearRegression())
make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))  # two or more classes
OneVsRestClassifier(LogisticRegression())
```

The course package has the same algorithms in `dmml.scratch`, and all three notebooks check them against scikit-learn.

## 12. Visual illustrations

![Cost against training step for six learning rates on a log scale](visualizations/learning_rates.png)

*0.001 is too slow. 0.1 works well. 1.0 jumps for ever between two places. 1.02 diverges. The limit is 1.0 only because there is one standardized feature. With six features in the exercises it falls to about 0.38.*

![Training error falls with the polynomial degree while the error on new plots rises sharply](visualizations/polynomial_error.png)

*Training error can only fall with the degree. The error on new plots is lowest at degree 2.*

![The yield response to nitrogen with an uncertainty band and an area with no data](visualizations/nitrogen_response.png)

*The peak was planted at 150 kg/ha. The model says 162, with a 95% range of 144 to 188. Beyond 220 there is no data at all.*

![Predicted against actual values in California, and a map of the residuals](visualizations/california_residuals.png)

*Real data. Values are capped at 500 thousand dollars, and neighbouring blocks have similar errors.*

## 13. Real-world case study: credit scoring

This case uses **real** data: 1,000 German loans from 1973 to 1975, in [notebook 3](notebooks/03_logistic_regression.ipynb).

| Step | Answer |
|---|---|
| **Problem** | Estimate which applicants will not repay |
| **Suitable algorithm** | Logistic regression: it gives a probability and reasons |
| **Baseline** | "All good": accuracy 0.700, no bad loan found |
| **Result at 0.5** | Accuracy 0.777, precision 0.672, recall 0.500, ROC-AUC 0.797 on 300 test loans |
| **In words** | It flagged 67 loans and 45 were bad. It missed the other 45 bad loans. |
| **With costs of 5 and 1** | On validation data, a threshold of 0.167 costs 360 units. A threshold of 0.5 costs 687, more than flagging everybody (490). |
| **Limitations** | Old, small, bad loans over-sampled, and some category names are wrong |
| **Ethical risk** | Personal status and foreign worker are in the table. We removed both, but other columns can still act for them. |
| **Commercial risk** | Costs are a rule from the data description, not from a real bank today |
| **Deployment** | A scorecard that supports an officer, with the main reasons shown, and regular checks |

![Confusion matrix, ROC curves for two models, and precision and recall for each threshold](visualizations/german_credit.png)

*Left: half of the bad loans are missed at 0.5. Middle: both models beat guessing. Right: a lower threshold gives more recall and less precision.*

**A second use: churn.** *Churn* means that a customer leaves. The exercise uses IBM's fictional telecom sample. The logic is the same, but the action is different: a phone call, not a refusal. A wrong flag costs a call, so the best threshold is low (about 0.22 with the invented costs).

## 14. Dataset explanation

| Dataset | Kind | Rows | Used for |
|---|---|---:|---|
| `kathmandu_property` | **Synthetic** | 1,500 | Simple and multiple regression, gradient descent |
| `california_housing` | **Real** (1990 census) | 20,640 | Regression on real data, residual map |
| `maize_yield` | **Synthetic** | 1,000 | Polynomial degree, nitrogen response, three classes |
| `german_credit` | **Real** (1973 to 1975) | 1,000 | Credit scoring |
| `nepal_loans` | **Synthetic** | 4,000 | Sigmoid, scratch comparison, checking learned weights |
| `telco_churn` | **Fictional sample** (IBM) | 7,043 | Exercise on churn |

Sources and licences are in the [dataset catalogue](../docs/dataset-catalog.md).

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md).

## 16. Expected learning outcomes

After the workshop you should have your own gradient descent that agrees with scikit-learn, a residual plot with a written comment, a credit model compared with its baseline, and a threshold that you can defend with costs.

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| Reporting only $R^2$ | It hides the size and pattern of errors | Add MAE and a residual plot |
| Reading a weight without "other things equal" | Related features change its meaning | Fit with and without the related features |
| Comparing raw weights to rank features | The units differ | Standardize first |
| Saying "the chance doubles" for an odds ratio of 2 | It is the odds that double | Convert to probabilities for a typical person |
| Gradient descent on raw columns | Very slow, or it diverges | Standardize |
| Choosing the degree by training error | The most complex curve always wins | Use cross-validation |
| Predicting far outside the data | The formula continues, the evidence does not | State the valid range |
| Always using a threshold of 0.5 | It assumes equal costs | Use the costs |
| Saying "X causes Y" | Regression shows association | Use an experiment, or a causal method |

## 18. Limitations

- **Straight effects only.** Interactions ("location multiplies the value of land") must be added by hand. Trees (Week 5) find them alone.
- **Sensitive to outliers.** Squared error lets one strange row pull the line.
- **Polynomials misbehave** at the edges and beyond the data.
- **Impossible answers.** Some California predictions were negative.
- **Many features, few rows.** With 25 random features and 40 rows, training $R^2$ was 0.75 on pure noise (see the solutions).
- **A probability is an average.** "25% risk" describes people with similar facts, not the future of one person.

## 19. Critical discussion

**Is logistic regression good enough for credit?** Hand and Henley (1997) reviewed the statistical methods used in credit scoring and the special problems of the field. Lessmann et al. (2015) later compared 41 classifiers on eight credit datasets. Random forests and some ensembles were significantly more accurate than logistic regression, and the authors warn that beating logistic regression no longer shows progress. Rudin (2019) answers from another side. For high-stakes decisions she argues against explaining black boxes afterwards, and says that interpretable models often perform about as well on structured data with meaningful features. The two papers do not fully contradict each other. One measures average accuracy. The other asks who carries the harm when an unexplained model is wrong. A bank needs both answers. Note also that a small gain in ROC-AUC may be worth a lot on a million loans and nothing on a thousand.

**Selection bias.** A lender learns the outcome only for the loans that it approved. Banasik, Crook and Thomas (2003) studied what this does to scoring models. In the exercises, a model trained only on approved applicants gives those with late payments a predicted risk of 10%, when 24% of them default. Its own test data cannot reveal this, because those people are missing from it.

**Data quality changes the conclusion.** The German credit data has been used in a large number of fairness studies. Fabris et al. (2022) report that its popular version has wrong variable codings, and that sex cannot be recovered from `personal_status`, although studies have used it that way. A mathematically perfect analysis of a mislabelled column is still wrong. *Before you trust a benchmark, read how it was made.*

**Fairness.** Removing a sensitive column does not remove the information. District, job type or phone model can stand in for it. A linear model at least shows which stand-ins it uses. Is it then acceptable to use "works in agriculture", if it really predicts risk and also marks a poorer group?

**Assumptions in use.** Failing the equal-spread assumption is not only a technical detail. In our property model, errors in the dearest quarter were more than twice as large as in the cheapest. If a tax office used it, the amounts would be least reliable exactly where they are largest.

**Privacy and commercial risk.** A churn model acts on people who did not ask to be scored, so collect only what the decision needs. Incentives also change behaviour. Once customers learn that threatening to leave brings a discount, the data that trained the model no longer describes them.

*For discussion:* a more accurate model would refuse 200 fewer good customers a year, but nobody could tell a refused person why. Would you use it?

## 20. Summary

- Linear regression predicts numbers by minimizing squared error. The normal equation and gradient descent give the same answer.
- A weight means "with the other features held constant".
- Standardize before gradient descent. Plot the cost to check the learning rate.
- Polynomial features bend the line. Choose the degree by validation, and never trust the curve outside the data.
- Logistic regression turns a linear score into a probability, and trains on log loss. Its weights are explained as odds ratios.
- Softmax handles several classes together.
- Compare with a baseline, check the residuals, and set the threshold from the costs.

## 21. Further reading

- Géron (2019), chapter 4, *Training Models*, and chapter 3, *Classification*, for the measures. **[Core]**
- Zaki and Meira (2020), chapter 23, *Linear Regression*, and chapter 24, *Logistic Regression*. **[Core]**
- Deisenroth, Faisal and Ong (2020), the parts on linear regression and on optimization with gradient descent.
- Hand, D. J. and Henley, W. E. (1997) 'Statistical classification methods in consumer credit scoring: a review', *Journal of the Royal Statistical Society: Series A*, 160(3), pp. 523-541.
- Lessmann, S., Baesens, B., Seow, H.-V. and Thomas, L. C. (2015) 'Benchmarking state-of-the-art classification algorithms for credit scoring: an update of research', *European Journal of Operational Research*, 247(1), pp. 124-136.
- Rudin, C. (2019) 'Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead', *Nature Machine Intelligence*, 1(5), pp. 206-215.
- Banasik, J., Crook, J. and Thomas, L. (2003) 'Sample selection bias in credit scoring models', *Journal of the Operational Research Society*, 54(8), pp. 822-832.
- Fabris, A., Messina, S., Silvello, G. and Susto, G. A. (2022) 'Algorithmic fairness datasets: the story so far', *Data Mining and Knowledge Discovery*, 36(6), pp. 2074-2152.
- Pace, R. K. and Barry, R. (1997) 'Sparse spatial autoregressions', *Statistics & Probability Letters*, 33(3), pp. 291-297.

Full details are in [references](../docs/references.md).

## 22. Self-assessment questions

1. Why does least squares square the residuals?
2. The weight of bedrooms is +32 alone and -2 with other features. Which is correct?
3. The cost of your model rises at every step. What is the most likely cause, and what do you try first?
4. A model has $R^2=-0.4$ on test data. What does that mean?
5. A logistic model gives $z=0$. What is $p$? What are the odds?
6. The weight of "years as a customer" is -0.4 in a churn model. What does one more year do?
7. Why is polynomial regression still called linear?
8. A model for a disease with 2% cases has 98% accuracy. Which two measures do you ask for?

<details>
<summary>Check your answers</summary>

1. So that positive and negative errors do not cancel, and large errors count more. The squared cost is also smooth, which gives an exact solution.
2. Both. They answer different questions. The first describes bigger houses. The second describes one more bedroom in a house of the same size.
3. The learning rate is too large, or the features are not standardized. Standardize, then divide the rate by 10.
4. The model is worse than predicting the mean of the test values every time.
5. $p=0.5$ and the odds are 1, or "1 to 1".
6. It multiplies the odds of leaving by $e^{-0.4}=0.67$, with other things equal.
7. Because the prediction is a weighted sum of columns. The columns are powers of $x$, but the weights enter in a linear way.
8. Precision and recall, compared with a baseline. "Nobody is ill" would also be 98% accurate.

</details>
