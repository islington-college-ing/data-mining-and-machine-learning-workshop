# Week 2 lecture notes: CRISP-DM and data preparation

[Week 2 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Methods compared](#93-comparing-the-methods) · [Case study](#13-real-world-case-study-a-loan-default-project) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Describe the six phases of CRISP-DM and explain why a project moves backwards as well as forwards. (LO1, LO2)
- Turn a business cost into a decision threshold. (LO1, LO6)
- Find common data quality problems, and choose and justify a treatment for each. (LO1)
- Calculate min-max values, z-scores, IQR limits and one-hot codes by hand. (LO1)
- Explain data leakage, and prevent it with a reusable pipeline. (LO1, LO6)

## 2. Introduction

Week 1 used clean, ready-made tables. Real projects do not start like that. They start with a vague request ("can we reduce bad loans?") and with data that was collected for another purpose.

This week answers two questions. **What are the steps** of a data mining project? And **how do we prepare data** so that a model can learn from it honestly?

**CRISP-DM** stands for *Cross-Industry Standard Process for Data Mining*. A group of companies designed it, and Wirth and Hipp (2000) described it. It belongs to no single industry and no single tool.

**Data preparation** (also called *preprocessing*) means everything done to the raw table before an algorithm sees it.

## 3. Why the topic matters

- **A good model can answer the wrong question.** A model may predict default well and still lose money, because nobody asked what each mistake costs.
- **Data problems travel.** Sambasivan et al. (2021) interviewed 53 AI practitioners in India, East and West African countries and the USA. They found that 92% had met *data cascades*: small, early data problems that caused larger harm later.
- **Leakage gives false hope.** A score can look excellent in the laboratory and fail in the first month of use.

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Success criterion** | A result, agreed before modelling, that counts as success | Cost per application below 0.70 units |
| **Imputation** | Filling a missing value with an estimate | Using the median income |
| **Noise** | Random error in a measurement | A blood pressure reading that is slightly wrong |
| **Outlier** | A value far away from the others | One income of Rs 16 lakh per month |
| **Normalization** (min-max) | Moving values into a fixed range, usually 0 to 1 | Pixel 255 becomes 1.0 |
| **Standardization** (z-score) | Expressing values as distances from the mean, in standard deviations | An exam mark of +1.5 |
| **Encoding** | Turning categories into numbers | `Gold` becomes 0, 1, 0 |
| **Feature engineering** | Making a new, more useful column from existing ones | Instalment divided by income |
| **Data leakage** | Using information in training that would not be available in real use | Scaling with test rows |
| **Pipeline** | One object that runs all preparation steps and the model in a fixed order | `Pipeline([...])` |
| **Drift** | A change in the data after the model was built | Incomes fall in a bad year |

> **Watch the names.** Some books call every kind of scaling "normalization". Check which formula they mean.

## 5. Theoretical explanation

### 5.1 The six phases of CRISP-DM

```mermaid
flowchart LR
    B["1. Business understanding"] --> D["2. Data understanding"]
    D --> P["3. Data preparation"]
    P --> M["4. Modelling"]
    M --> E["5. Evaluation"]
    E --> X["6. Deployment"]
    D -.->|"the data cannot answer this"| B
    M -.->|"a feature is missing"| P
    E -.->|"goal not met"| B
    X -.->|"the world has changed"| B
```

| Phase | Main tasks | Output |
|---|---|---|
| **1. Business understanding** | Agree the decision, the costs, the limits and the success criteria | A one-page project plan |
| **2. Data understanding** | Collect, describe, explore, and check quality | A data quality report |
| **3. Data preparation** | Select, clean, build features, join, format | A clean table and the code that made it |
| **4. Modelling** | Choose algorithms, plan the test, train, tune | Compared models |
| **5. Evaluation** | Compare with the business goal, review the process, decide the next step | A decision: use it, improve it or stop |
| **6. Deployment** | Put it to use, train the users, monitor, maintain | A working service and a plan for its care |

**Analogy.** It is like building a house. You talk to the family, survey the land, prepare the ground and materials, build, inspect, and move in. A bad survey can change the plan. After people move in, the house still needs care.

**The backward arrows are normal.** In [notebook 1](notebooks/01_crisp_dm_walkthrough.ipynb), modelling showed that the repayment burden was missing from the features. We went back to preparation and added one column. The validation ROC-AUC of logistic regression rose from 0.775 to 0.796.

### 5.2 Data quality

Check these six points in phase 2. Counting missing values covers only the first.

| Dimension | Question | Example of a failure |
|---|---|---|
| **Completeness** | Is anything missing? | 6% of incomes are blank |
| **Validity** | Is the value possible? | House age of -4 years |
| **Consistency** | Do columns agree with each other? | Age 25 with 29 years of work |
| **Uniqueness** | Is each thing recorded once? | The same house listed twice |
| **Accuracy** | Is the value true? | 17.5 lakh typed instead of 175 |
| **Timeliness** | Is it recent enough? | Prices from before an earthquake |

Accuracy is the hardest, because a wrong value can pass every other check. Often only the people who collected the data can tell.

### 5.3 Missing values

**First ask why the value is missing.** Rubin (1976) showed when the reason for the gaps can be ignored. The three usual types are:

| Type | The gap depends on | Example | What helps |
|---|---|---|---|
| **MCAR**: missing completely at random | Nothing relevant | A form was lost | Most methods. Only data is lost. |
| **MAR**: missing at random | Another **recorded** column | Farmers leave income blank more often | Imputation that uses that column |
| **MNAR**: missing not at random | The **missing value itself** | High earners hide their income | Outside knowledge, or changing how data is collected |

![Three histograms of income: data lost at random, data lost for farmers, and data hidden by high earners](visualizations/missing_mechanisms.png)

*From [notebook 2](notebooks/02_cleaning_and_preprocessing.ipynb), synthetic data. The true mean is 58.7 thousand rupees. The visible mean is 58.5 (MCAR), 63.2 (MAR) and 46.6 (MNAR). Filling with the mean of the same job repairs MAR (58.4) but not MNAR (48.5).*

> **"Missing at random" is a confusing name.** It does **not** mean purely random. It means random *once you take the other recorded columns into account*.

**Then choose a treatment.**

| Method | How it works | Use it when | Weakness |
|---|---|---|---|
| **Drop rows** | Delete incomplete rows | Very few gaps, MCAR | Loses data, and can bias the sample |
| **Median** | Fill with the middle value | Numeric, skewed columns | Every gap gets the same value, so spread shrinks |
| **Most frequent** | Fill with the most common category | Categories | Makes the big group bigger |
| **Missing indicator** | Add a column: 1 if the value was blank | The gap may carry information | More columns. Can be exploited by applicants. |
| **KNN imputation** | Average the value of the most similar rows | Columns are related, table is not huge | Slow on large tables, needs scaling |
| **Domain rule** | Work it out from other facts | A formula exists | Someone must know it |

### 5.4 Noise and outliers

An **outlier** may be an error, or it may be the most important row in the table. A payment of Rs 5,00,000 may be a typing mistake, a genuine purchase of land or a fraud.

1. **Find** candidates with a plot or a rule such as the IQR rule.
2. **Ask** what they are.
3. **Act:** correct a proven error; keep a true value; reduce its influence with a robust scaler or a logarithm; or set a limit (*capping*). Delete only when you can explain why.

**Noise** is reduced with better measurement, repeated readings, or grouping into bands (*binning*). Too much smoothing also removes the signal.

### 5.5 Scaling

Income may run from 8,000 to 2,86,000 while late payments run from 0 to 4. An algorithm that measures distance will see almost nothing except income. Scaling gives each column a similar voice.

- **It matters for** KNN, K-Means, PCA, support vector machines, neural networks, and any model trained by gradient descent or with a penalty on weights.
- **It does not matter for** decision trees and forests, because they look at one column at a time.

### 5.6 Encoding categories

- **One-hot encoding** makes one column of 0 and 1 for each category. Use it when there is **no order**: province, payment method.
- **Ordinal encoding** uses 0, 1, 2 and so on. Use it when there **is an order**: poor, fair, good. State the order yourself. scikit-learn uses the alphabet by default, and puts "Poor" above "Good".

For a linear model without regularization, one of the one-hot columns can be calculated from the others. This is the *dummy variable trap*, and it is avoided by dropping one column (`drop="first"`). With many categories, such as postcodes, one-hot creates hundreds of thin columns. Group the rare ones first.

### 5.7 Feature engineering

A new column can give the model knowledge that it cannot discover alone. Common kinds are:

- **Ratios:** instalment divided by income, price per aana.
- **Differences and ages:** days since the last visit.
- **Parts of a date:** month, weekday, festival season or not.
- **Transformations:** the logarithm of a long-tailed amount.

Good features come from people who know the business. Week 9 continues this topic.

### 5.8 Data leakage

**Leakage** is the use of information in training that would not be available when the model is used. Kaufman et al. (2012) treat it as one of the most important mistakes in data mining.

| Kind | Example | How to prevent it |
|---|---|---|
| **Preprocessing leakage** | Fitting a scaler, imputer or feature selector on all rows | Put every fitted step in a pipeline |
| **Duplicate leakage** | The same person in training and test sets | Split first, and split by person |
| **Target leakage** | A column known only after the event, such as `recovery_calls` | Ask: would I have this on the day of the decision? |
| **Time leakage** | Training on 2025 to predict 2024 | Split by date |

![Bar chart of ROC-AUC with and without leakage for three experiments](visualizations/leakage.png)

*From [notebook 2](notebooks/02_cleaning_and_preprocessing.ipynb). A: selecting columns before the split gave 0.955 on pure random noise, where the honest score was 0.484. B: copying rows before the split gave 0.971 instead of 0.761. C: scaling before the split changed almost nothing in this large, simple table.*

### 5.9 Pipelines

```mermaid
flowchart LR
    R["Raw row"] --> N["Numeric columns"]
    R --> C["Category columns"]
    N --> N1["Median imputer"] --> N2["Standard scaler"]
    C --> C1["Most frequent imputer"] --> C2["One-hot encoder"]
    N2 --> J["Joined table"]
    C2 --> J
    J --> M["Model"] --> O["Probability"]
```

A `ColumnTransformer` sends each group of columns to its own steps. A `Pipeline` runs the steps in order. When you call `fit`, everything is learned from the training rows. When you call `predict`, the stored values are **reused**, never recalculated. This gives three benefits: no leakage from preprocessing, the same treatment for new data, and one file to deploy.

## 6. Mathematical foundations

### 6.1 Every preparation step is a small model

A scaler has parameters, just as a regression has weights. Fitting the scaler means estimating $\theta$ from data, and transforming means applying a function with that $\theta$:

$$\theta = \text{fit}(X_{train}), \qquad X'_{train} = g(X_{train};\theta), \qquad X'_{test} = g(X_{test};\theta)$$

- $\theta$ (theta) is what the step learns: a mean and a standard deviation, a median, or a list of categories.
- $g$ is the transformation.

The same $\theta$ is used for both sets. If $\theta$ were calculated from $X_{test}$ as well, the test set would have helped to build the model. That is the formal reason for "fit on training data only".

### 6.2 The cost of a decision

Let $p$ be the predicted probability of default. Let $C_{FN}$ be the cost of approving a bad loan and $C_{FP}$ the cost of refusing a good one. Refusing is cheaper when its expected cost is lower:

$$(1-p)\,C_{FP} \lt p\,C_{FN} \quad\Longrightarrow\quad p \gt t^{*} = \frac{C_{FP}}{C_{FP}+C_{FN}}$$

This rule needs probabilities that can be trusted. If the model says 0.2, about 20 in 100 such people should default. That property is called *calibration*. Week 8 returns to it.

## 7. Important formulas

| Formula | What it calculates | When to use it | Example and meaning |
|---|---|---|---|
| $x' = \frac{x-x_{min}}{x_{max}-x_{min}}$ | Min-max value, from 0 to 1 | A bounded input is needed and there are no extreme values | 50 in the range 20 to 160 gives 0.214: close to the bottom |
| $z = \frac{x-\bar{x}}{s}$ | Distance from the mean, in standard deviations | Most linear and distance models | $z=-0.2$: slightly below average |
| $x_r = \frac{x-\text{median}}{IQR}$ | Distance from the median, in IQRs | Outliers are present | 0.5: half an IQR above the middle |
| $IQR = Q_3-Q_1$ | Width of the middle half of the data | To describe spread, and in the outlier rule | 20: the middle half covers 20 units |
| $[\,Q_1-1.5\,IQR,\; Q_3+1.5\,IQR\,]$ | Range of usual values | To flag outliers for checking | 0 to 80: 160 is flagged |
| $t^{*} = \frac{C_{FP}}{C_{FP}+C_{FN}}$ | Lowest-cost threshold | Mistakes have different costs | $1/(1+5)=0.167$: refuse from 16.7% |
| $EMI = \frac{P\,r}{1-(1+r)^{-n}}$ | Equal monthly instalment | To build the repayment ratio | See example 5 |

**Symbols.** $x$ is one value. $x_{min}$, $x_{max}$, $\bar{x}$ and $s$ are the smallest value, largest value, mean and standard deviation of the column in the **training data**. $Q_1$ and $Q_3$ are the values with 25% and 75% of the data below them. $C_{FP}$ and $C_{FN}$ are the costs of a false alarm and of a missed case. $P$ is the loan amount, $r$ is the monthly interest rate as a fraction, and $n$ is the number of months.

## 8. Step-by-step numerical examples

Examples 1 to 3 use five monthly incomes in thousand rupees: **20, 30, 40, 50, 160**.

### Example 1: min-max scaling

1. Smallest value 20, largest value 160. Range: $160-20=140$.
2. For 50: $(50-20)/140 = 0.214$.
3. All five: 0, 0.071, 0.143, 0.214, 1.

**Interpretation.** One large income pushed four ordinary people into the bottom fifth of the scale. A new income of 230 would become $210/140=1.5$, outside the range. That is expected, because the range came from training data.

### Example 2: z-score

1. Mean: $300/5 = 60$.
2. Squared differences: 1600, 900, 400, 100, 10000. Sum: 13000.
3. Standard deviation, dividing by $n$ as scikit-learn does: $\sqrt{13000/5} = 50.99$.
4. For 50: $(50-60)/50.99 = -0.196$. For 160: $100/50.99 = 1.961$.

**Interpretation.** Four of five people are "below average", because the outlier pulled up both the mean and the spread. The z-score of the outlier is under 2, so the popular rule "flag anything beyond 3 standard deviations" would miss it. In small samples an outlier can hide itself.

### Example 3: the IQR rule

1. $Q_1=30$, $Q_3=50$, so $IQR = 20$.
2. Lower limit: $30 - 1.5\times20 = 0$. Upper limit: $50+1.5\times20 = 80$.
3. 160 is above 80, so it is flagged.

**Interpretation.** Quartiles barely react to one extreme value, so this rule finds what the z-score missed. "Flagged" means "please check", not "delete".

![Five incomes on one axis after min-max, z-score and robust scaling, with the outlier marked](visualizations/scaling_outlier.png)

*None of the methods removes the outlier. They differ in how much room they leave for the ordinary values.*

### Example 4: one-hot encoding

The collateral values are Gold, None and Land. The categories in alphabetical order are Gold, Land, None.

| Row | Collateral | Gold | Land | None |
|---:|---|---:|---:|---:|
| 1 | Gold | 1 | 0 | 0 |
| 2 | None | 0 | 0 | 1 |
| 3 | Land | 0 | 1 | 0 |
| 4 | *Shares (not seen in training)* | 0 | 0 | 0 |

**Interpretation.** Each known row has exactly one 1. The distance between any two known categories is the same, $\sqrt{2}$, so no false order is created. The codes 0, 1, 2 would have told the model that None is "twice" Land.

### Example 5: a feature from three columns

A person earns Rs 65,000 a month and asks for Rs 9,00,000 at 13.5% per year over 36 months.

1. Monthly rate: $r = 0.135/12 = 0.01125$.
2. $(1.01125)^{-36} = 0.6685$, so the bottom of the fraction is $1-0.6685 = 0.3315$.
3. $EMI = 900000\times0.01125/0.3315 = 10125/0.3315 \approx$ Rs 30,542.
4. Ratio: $30542/65000 = 0.47$.

**Interpretation.** Almost half of the income would go to this loan. No single original column said so.

### Example 6: KNN imputation

Income is missing for D. The other two columns are already scaled. Use $k=2$.

| Person | Age (scaled) | Loan (scaled) | Income (thousand Rs) | Distance to D |
|---|---:|---:|---:|---|
| A | 0.2 | 0.3 | 40 | $\sqrt{0.1^2+0.2^2}=0.224$ |
| B | 0.4 | 0.4 | 50 | $\sqrt{0.1^2+0.1^2}=0.141$ |
| C | 0.9 | 0.8 | 120 | $\sqrt{0.6^2+0.3^2}=0.671$ |
| **D** | 0.3 | 0.5 | **?** | |

The two nearest are B and A. The estimate is $(50+40)/2 = 45$.

**Interpretation.** The mean of all three would be 70, pulled up by C, who is not similar to D. KNN used only similar people.

## 9. Algorithm explanation

### 9.1 KNN imputation

1. Scale the numeric columns, leaving the gaps as they are.
2. For a row with a gap, measure the distance to every training row, using only the columns that both rows have.
3. Keep the $k$ closest rows that **do** have the missing column.
4. Fill the gap with their average.

It assumes that rows which are similar in the known columns are similar in the missing one. If the columns are unrelated, it adds effort and no accuracy. Troyanskaya et al. (2001) compared it with other methods on gene data and found it more accurate than row averages there.

### 9.2 Cleaning a messy table

Work in this order, because each step can reveal problems for the next:

1. Convert units and types.
2. Fix spelling, capital letters and spaces.
3. Remove duplicates. Many are visible only after steps 1 and 2.
4. Replace impossible values with "missing".
5. Flag suspicious values and ask.
6. Only now impute, scale and encode, **inside the pipeline**.

Steps 1 to 5 use fixed rules that do not learn from the data, so they can run before the split. Step 6 learns numbers from the data, so it must come after.

In cross-validation, the whole pipeline is fitted again on the training folds of each round, so no step ever sees the validation fold.

### 9.3 Comparing the methods

**Scaling methods.** Scores are from [notebook 2](notebooks/02_cleaning_and_preprocessing.ipynb), section 8, on `nepal_loans` (synthetic), with 3,000 training and 1,000 test rows, using KNN with $k=25$. Always answering "repaid" scores 0.746 accuracy.

| Criterion | No scaling | Min-max | Standard | Robust |
|---|---|---|---|---|
| **Accuracy** | 0.738 | 0.758 | 0.795 | 0.791 |
| **Precision / recall** | 0.375 / 0.047 | 0.636 / 0.110 | 0.702 / 0.335 | 0.703 / 0.307 |
| **ROC-AUC** | 0.573 | 0.691 | 0.759 | 0.749 |
| **Training time** | Under 1 s | Under 1 s | Under 1 s | Under 1 s |
| **Interpretability** | Original units | Position in the range | Distance from the average | Distance from the middle |
| **Computational requirements** | None | Two numbers per column | Two numbers per column | Quartiles, which need sorting |
| **Scalability** | Any size | One pass over the data | One pass over the data | Slower on very large columns |
| **Limitations** | Large units dominate | One extreme value squeezes the rest | Mean and spread react to outliers | Outliers stay large |
| **Suitable use cases** | Decision trees | Pixels, bounded inputs | Default for linear and distance models | Money and other long-tailed columns |

For logistic regression on the same split, the three scalers gave almost equal ROC-AUC (0.783 to 0.784). **The effect of scaling depends on the algorithm.**

**Imputation methods.** The error is the average distance from the true income, which this synthetic table lets us work out. The scores are for logistic regression in the same notebook.

| Criterion | Most frequent | Median | Median + indicator | KNN ($k=10$) |
|---|---|---|---|---|
| **Average error (Rs)** | Not measured | 24,177 | 24,177 | 18,213 |
| **Accuracy** | 0.795 | 0.796 | 0.797 | 0.799 |
| **Precision / recall** | 0.664 / 0.390 | 0.671 / 0.386 | 0.673 / 0.390 | 0.678 / 0.398 |
| **ROC-AUC** | 0.783 | 0.784 | 0.784 | 0.784 |
| **Training time** | Under 1 s | Under 1 s | Under 1 s | Under 1 s, but grows quickly |
| **Interpretability** | Very clear | Very clear | Clear, and shows the gap | Harder: depends on the neighbours |
| **Computational requirements** | One value per column | One value per column | One extra column per gap column | Keeps the whole training table |
| **Scalability** | Excellent | Excellent | Excellent | Poor on very large tables |
| **Limitations** | Enlarges the main group | Shrinks the spread | People can exploit it | Needs scaling and related columns |
| **Suitable use cases** | Categories | A first choice for numbers | Gaps that carry meaning | Smaller tables with related columns |

**Reading both tables together.** KNN imputation was clearly closer to the truth, but the final model did not improve. Judge a preparation step by its effect on the final goal.

## 10. Algorithm pseudocode

```text
PREPARE-AND-TRAIN(raw table, target, model)
    fix units, spelling, duplicates and impossible values with fixed rules
    split the rows into TRAIN and TEST
    for each numeric column
        m <- median of the column in TRAIN;  fill gaps with m
        a, s <- mean and standard deviation in TRAIN;  x <- (x - a) / s
    for each category column
        f <- most frequent value in TRAIN;  fill gaps with f
        C <- list of categories in TRAIN;  replace x by one 0/1 column per item of C
    fit the model on the prepared TRAIN rows
    store m, a, s, f, C and the model together

SCORE(new row)
    apply the STORED m, a, s, f and C          (calculate nothing new)
    return the model's prediction
```

```text
KNN-IMPUTE(training table T, row q with a gap in column j, k)
    for each row i of T where column j is present
        distance[i] <- distance between q and i on the columns both have
    nearest <- the k rows with the smallest distance
    return the average of column j over nearest
```

## 11. Python implementation

```python
import numpy as np


class ScratchScaler:
    """Median imputation, then standardization. Learns from training rows only."""

    def fit(self, X):
        self.median_ = np.nanmedian(X, axis=0)
        filled = np.where(np.isnan(X), self.median_, X)
        self.mean_, self.std_ = filled.mean(axis=0), filled.std(axis=0)
        return self

    def transform(self, X):
        filled = np.where(np.isnan(X), self.median_, X)
        return (filled - self.mean_) / self.std_


train = np.array([[20.0, 1], [30, 2], [np.nan, 3], [50, 4]])
scaler = ScratchScaler().fit(train)
print(scaler.transform(np.array([[np.nan, 2.0]])).round(3))  # [[-0.229 -0.447]]
```

The library version, as used in both notebooks:

```python
numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
words = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
prep = ColumnTransformer([("num", numbers, numeric_columns), ("cat", words, category_columns)])
model = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)
joblib.dump(model, "model.joblib")
```

## 12. Visual illustrations

![The CRISP-DM cycle with six phases, forward arrows and dashed arrows going back](visualizations/crisp_dm_cycle.png)

*The six phases. Dashed arrows are the usual returns.*

![Three bar charts of default rate by repayment burden, late payments and collateral](visualizations/loan_default_eda.png)

*Data understanding on synthetic loans. Default rises with the repayment burden and with past late payments.*

![Average cost per application for each threshold, with two simple policies for comparison](visualizations/cost_threshold.png)

*Evaluation in business terms. The lowest cost is near a threshold of 0.17, not 0.5.*

## 13. Real-world case study: a loan default project

The data is synthetic, so the numbers show the method and say nothing about banks in Nepal. All results are from [notebook 1](notebooks/01_crisp_dm_walkthrough.ipynb).

| Step | Answer |
|---|---|
| **Problem** | A bank wants to lose less money on loans that are not repaid |
| **Why it matters** | Losses raise the price of credit for everyone. Wrong refusals shut out reliable people. |
| **Costs assumed** | 5 units for a default, 1 unit for a good customer refused |
| **Success criteria** | ROC-AUC of at least 0.70, and a lower cost than the best simple rule |
| **Data findings** | 4.1% of people would have started work before age 14. 22.9% have an instalment above their income. |
| **Suitable algorithms** | Logistic regression, because reasons for refusal are needed. KNN as a comparison. |
| **Baseline** | Refuse everyone: 0.746 units per application. Approve everyone: 1.269. |
| **Result** | Test ROC-AUC 0.784. Cost 0.559 at the threshold 0.17, and 0.831 at 0.50 |
| **Limitations** | At the low threshold, 53.5% of applicants are refused and only 38.8% of those would have defaulted |
| **Ethical risk** | Good payers in agriculture are refused more often (50%) than good payers in business (40%) |
| **Commercial risk** | The cost ratio is a guess. If it is wrong, the policy is wrong. Refusing half of the market may lose more than it saves. |
| **Deployment** | One saved file, used as a second opinion for an officer, with a monthly drift report |

## 14. Dataset explanation

| Dataset | Kind | Rows | Used for |
|---|---|---:|---|
| `nepal_loans` | **Synthetic** | 4,000 | The CRISP-DM project, imputation, scaling and leakage |
| Messy listings (typed in the notebook) | **Invented** | 12 | Cleaning practice |
| Random noise (made in the notebook) | **Artificial** | 100 | Showing leakage |
| `hotel_bookings` | **Synthetic** | 3,000 | Exercises |
| `california_housing` | **Real** | 20,640 | Exercises: real gaps and a capped column |

Sources and licences are in the [dataset catalogue](../docs/dataset-catalog.md).

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md).

## 16. Expected learning outcomes

After the workshop you should have a saved loan pipeline that scores a new application, a cleaned version of the messy table with a reason for every change, and a chart that proves to a colleague why leakage matters.

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| Starting with the algorithm | You may solve the wrong problem | Write the decision and the costs first |
| Calling `fit_transform` on the test set | The test set gets its own scale | Use a pipeline |
| Selecting features before the split | It creates false success | Put selection in the pipeline |
| Filling gaps without asking why | MNAR gaps stay biased | Find out how the data was collected |
| Deleting all outliers | True and important cases disappear | Flag, ask, then decide |
| Ordinal codes for unordered categories | The model learns a false order | One-hot encode |
| Reading "None" as missing | A real answer is lost | Check the data dictionary and the loader |
| Using a threshold of 0.5 by habit | It assumes equal costs | Calculate the threshold from the costs |

## 18. Limitations

- **CRISP-DM is a frame, not a method.** It says what to do, and not how well it was done.
- **Imputation invents data.** After filling, the table looks complete and more certain than it is.
- **The IQR rule assumes one central group.** In very skewed columns it flags many normal rows.
- **Pipelines stop only one kind of leakage.** Target leakage, time leakage and duplicated people need human attention.
- **Costs are hard to state.** The harm to a refused family does not appear in the bank's accounts.

## 19. Critical discussion

**How common is leakage in published work?** Kapoor and Narayanan (2023) collected reviews from 17 scientific fields and found leakage affecting 294 papers. In a case study on predicting civil war, they re-examined papers which claimed that complex models beat logistic regression. When the errors were corrected, the complex models were not substantially better. The lesson for a Level 7 student is direct: a surprising score is a reason to search for a mistake before it is a reason to celebrate. Our experiment B shows how little it takes. One line of code in the wrong place moved ROC-AUC from 0.761 to 0.971.

**Is CRISP-DM still enough?** Schröer, Kruse and Marx Gómez (2021) reviewed studies that used it. It is still treated as the standard, but most of the studies did not include deployment. The process also says little about versions of data and models, privacy or fairness. Critics can say that it describes a project that ends, while a deployed model is a service that never ends. Defenders can answer that phase 6 includes monitoring and leads to a new cycle. Which reading do you find more convincing?

**Bias enters through cleaning.** Each cleaning decision can change who is represented.

- Dropping incomplete rows removes people with irregular paperwork, who are often poorer or from remote areas.
- Filling a missing collateral with "Land or house" treats landless people as owners.
- A missing indicator may punish people who value their privacy.
- A rule for "impossible" values reflects what the analyst thinks is normal.

**Selection bias cannot be cleaned away.** A bank sees repayment only for loans that it approved. A model trained on them has never seen the people who were refused. Week 3 returns to this.

**Privacy.** Good preparation asks for more detail, and data protection asks for less. Before you add a column, ask whether the improvement is worth holding that fact about a person. In notebook 1 we dropped `province`, and the exercises show that nothing was lost.

**Commercial risk and scale.** Pipelines that fit in memory work well for a table of this size. With hundreds of millions of rows, KNN imputation becomes impractical, and medians must be approximated. A saved model also ties the company to a library version. Someone has to own the updates.

*For discussion:* at a cost ratio of 5 to 1, the model refuses about half of all applicants. The bank saves money. Who should be in the room when that ratio is chosen?

## 20. Summary

- CRISP-DM has six phases, and going back is part of the process.
- Agree the decision, the costs and the success criteria before modelling.
- Ask why a value is missing before you fill it. MNAR gaps need outside knowledge.
- Min-max gives a fixed range, z-scores suit most models, and robust scaling handles outliers.
- One-hot encoding is for categories with no order. For ordered ones, state the order yourself.
- Leakage can make noise look like knowledge. Split first, and keep every learned step in a pipeline.
- Save the whole pipeline, not only the model.

## 21. Further reading

- Géron (2019), chapter 2, *End-to-End Machine Learning Project*. **[Core]**
- Zaki and Meira (2020), chapter 2, *Numeric Attributes*, and chapter 3, *Categorical Attributes*. **[Core]**
- Wirth, R. and Hipp, J. (2000) 'CRISP-DM: towards a standard process model for data mining', *Proceedings of the 4th International Conference on the Practical Applications of Knowledge Discovery and Data Mining*, pp. 29-39.
- Kapoor, S. and Narayanan, A. (2023) 'Leakage and the reproducibility crisis in machine-learning-based science', *Patterns*, 4(9), article 100804.
- Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012) 'Leakage in data mining: formulation, detection, and avoidance', *ACM Transactions on Knowledge Discovery from Data*, 6(4), article 15.
- Rubin, D. B. (1976) 'Inference and missing data', *Biometrika*, 63(3), pp. 581-592.
- Sambasivan, N. et al. (2021) '"Everyone wants to do the model work, not the data work": data cascades in high-stakes AI', *Proceedings of the 2021 CHI Conference on Human Factors in Computing Systems*.
- Schröer, C., Kruse, F. and Marx Gómez, J. (2021) 'A systematic literature review on applying CRISP-DM process model', *Procedia Computer Science*, 181, pp. 526-534.
- Troyanskaya, O. et al. (2001) 'Missing value estimation methods for DNA microarrays', *Bioinformatics*, 17(6), pp. 520-525.

Full details are in [references](../docs/references.md).

## 22. Self-assessment questions

1. Name the six phases of CRISP-DM in order. Give one reason to go back from phase 5 to phase 1.
2. People with large debts leave the "total debt" box empty. Is this MCAR, MAR or MNAR? Will median imputation fix it?
3. A column has the minimum 5, the maximum 25 and the mean 10. What is the min-max value of 10?
4. Why must the scaler be fitted on training data only?
5. A colleague encodes provinces as 1 to 7 for a linear model. What is wrong?
6. A default costs nine times as much as a refused good customer. What is the threshold? What happens to the number of refusals?
7. Give one example of target leakage in predicting hospital readmission.

<details>
<summary>Check your answers</summary>

1. Business understanding, data understanding, data preparation, modelling, evaluation, deployment. The model may be accurate but the refusal rate unacceptable, so the goal or the costs must be discussed again.
2. MNAR, because the gap depends on the missing value. The median will be too low for these people, so it does not fix the bias. A missing indicator or another data source may help.
3. $(10-5)/(25-5) = 0.25$.
4. Otherwise the test rows influence the numbers used in training. The test would no longer be independent.
5. It says that province 7 is seven times province 1, and that provinces have an order. Use one-hot encoding.
6. $1/(1+9) = 0.10$. More applicants are refused than with a threshold of 0.5.
7. For example, a column with the number of follow-up visits after the readmission, or a discharge code that is written only when the patient returns.

</details>
