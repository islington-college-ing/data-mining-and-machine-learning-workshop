# Week 1 lecture notes: Introduction to data mining and machine learning

[Week 1 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Case study](#13-real-world-case-study-early-warning-for-student-drop-out) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Explain data mining and machine learning, and how they relate to AI and deep learning. (LO1)
- Tell supervised from unsupervised learning, and classification from regression. (LO1)
- Name the parts of a dataset and explain why it is split into training, validation and test sets. (LO1)
- Recognize overfitting and underfitting from a chart. (LO1)
- Describe applications in several industries, with their limits and ethical risks. (LO2)

## 2. Introduction

A bank receives thousands of loan applications. A hospital holds years of patient records. A supermarket prints a receipt for every sale. Somewhere in that data are patterns that could help people decide better.

**Data mining** is the process of finding useful, valid and understandable patterns in large amounts of data. **Machine learning (ML)** is a set of methods that let a computer improve at a task by learning from examples, instead of following rules written by hand.

They overlap. Data mining is the whole journey from question to decision. Machine learning supplies many of the tools used on the way.

## 3. Why the topic matters

- **Rules do not scale.** Nobody can write by hand every rule that separates fraud from honest payments. Fraud also changes, so the rules would need rewriting constantly.
- **Decisions affect people.** A model that decides who gets a loan can help or harm thousands of families. You need to understand it well enough to question it.
- **It is the base for the other eleven weeks.** Training, testing and overfitting return every week.

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Observation** (row, instance) | One thing we have data about | One student |
| **Feature** (input, attribute) | A fact we know before predicting | Attendance |
| **Target** (label, output) | What we want to predict | Dropped out: yes or no |
| **Model** | A rule, learned from data, that turns features into a prediction | A logistic regression |
| **Training** | Adjusting the model so that it fits known examples | `model.fit(X, y)` |
| **Parameter** | A number the model learns by itself | A regression weight |
| **Hyperparameter** | A setting you choose before training | `k` in k-nearest neighbours |
| **Generalization** | Working well on new, unseen data | The real goal |
| **Baseline** | The score of a very simple method | Always guess the most common class |

## 5. Theoretical explanation

### 5.1 AI, machine learning, deep learning and data mining

```mermaid
flowchart TB
    subgraph AI["Artificial intelligence: machines doing tasks that seem to need intelligence"]
        R["Hand-written rules, search, planning"]
        subgraph ML["Machine learning: learning from examples"]
            C["Regression, trees, clustering"]
            subgraph DL["Deep learning: neural networks with many layers"]
                D["Image recognition, language models"]
            end
        end
    end
    DM["Data mining: the process of turning data into decisions"] -->|uses| ML
    DM -->|also uses| S["Statistics, databases, visualization"]
```

**Analogy.** AI is the whole field of medicine. Machine learning is one specialism in it. Deep learning is a sub-specialism with powerful but expensive equipment. Data mining is running the clinic: asking what is wrong, choosing tests, treating the patient and checking the result.

### 5.2 Types of learning

| Type | What the data contains | What the model does | Example |
|---|---|---|---|
| **Supervised** | Features and known answers | Learns to predict the answer | Will this loan be repaid? |
| **Unsupervised** | Features only | Looks for structure | What kinds of shopper do we have? |
| **Semi-supervised** | A few answers, many blanks | Uses both | Classifying scans when only some are labelled |
| **Reinforcement** | Rewards after actions | Learns by trial and error | Teaching a robot to walk |

This module covers the first two in depth.

![Three plots of the same flowers: without labels, grouped by K-Means, and coloured by true species](visualizations/supervised_vs_unsupervised.png)

*The same flowers three ways. Left: what an unsupervised model is given. Middle: the groups it proposes. Right: the true labels that a supervised model would learn from.*

### 5.3 Classification and regression

Both are supervised. The difference is the target.

- **Classification** predicts a category: spam or not spam, one of ten digits.
- **Regression** predicts a number: a house price, tomorrow's temperature.

A quick test: would it make sense to average two answers? The average of Rs 80 lakh and Rs 100 lakh makes sense, so price is regression. The average of "cat" and "dog" does not, so that is classification.

> **Watch the name.** *Logistic regression* is used for **classification**. Week 3 explains why it has that name.

### 5.4 Types of data

| Type | Meaning | Example | Can you average it? |
|---|---|---|---|
| **Nominal** | Names with no order | Province | No |
| **Ordinal** | Names with an order | Low, medium, high | Not safely |
| **Discrete** | Counts | Number of late payments | Yes |
| **Continuous** | Measurements | Income | Yes |

Data also comes **structured** (tables), **semi-structured** (JSON, web logs) and **unstructured** (text, images, sound). Most business data mining still uses tables.

### 5.5 Training, validation and testing

```mermaid
flowchart LR
    D[All data] --> TR["Training set<br/>about 60%"]
    D --> VA["Validation set<br/>about 20%"]
    D --> TE["Test set<br/>about 20%"]
    TR -->|fit the models| M[Several models]
    M --> VA
    VA -->|choose the best| B[One model]
    B --> TE
    TE -->|report once| R[Final score]
```

**Analogy.** Training data is the practice paper. Validation data is the mock exam. Test data is the real exam, sat once. If you keep checking the test set and adjusting, it slowly becomes practice too, and the final score stops being honest.

### 5.6 Overfitting and underfitting

- **Underfitting:** the model is too simple and misses the real pattern. It does badly on training **and** new data.
- **Overfitting:** the model is too flexible and memorizes noise. It does very well on training data and badly on new data.

![Accuracy of k-nearest neighbours for many values of k, on training and validation data](visualizations/overfitting_knn.png)

*From [notebook 2](notebooks/02_first_models.ipynb). At k = 1 the model is perfect on training data and poor on validation data: overfitting. At k = 321 and above both scores fall to the baseline: underfitting.*

## 6. Mathematical foundations

Supervised learning assumes that the target depends on the features through some unknown function, plus noise that cannot be predicted:

$$y = f(x) + \varepsilon$$

- $y$ is the target.
- $x$ is the list of features for one observation.
- $f$ is the true, unknown relationship.
- $\varepsilon$ (epsilon) is random noise, with an average of zero.

We never see $f$. We build an estimate $\hat{f}$ ("f hat") and predict $\hat{y} = \hat{f}(x)$. To learn, we pick the $\hat{f}$ that makes the average **loss** on the training data small:

$$\text{training error} = \frac{1}{n}\sum_{i=1}^{n} L\big(y_i, \hat{f}(x_i)\big)$$

- $n$ is the number of training observations.
- $L$ is a loss function: a number that says how bad one prediction is.

What we really care about is the average loss on **new** data. The difference between the two is the **generalization gap**. Overfitting is a large gap.

## 7. Important formulas

| Formula | What it calculates | When to use it |
|---|---|---|
| $\bar{x} = \frac{1}{n}\sum x_i$ | Mean: the balance point | Roughly symmetric data |
| $s = \sqrt{\frac{\sum (x_i-\bar{x})^2}{n-1}}$ | Standard deviation: typical distance from the mean | To describe spread |
| $r = \frac{\sum (x_i-\bar{x})(y_i-\bar{y})}{\sqrt{\sum (x_i-\bar{x})^2}\sqrt{\sum (y_i-\bar{y})^2}}$ | Correlation: how closely two columns follow a straight line, from -1 to 1 | To screen numeric pairs |
| $\text{accuracy} = \frac{\text{correct}}{\text{total}}$ | Share of right predictions | Balanced classes only |

In every row, $x_i$ and $y_i$ are single values, $\bar{x}$ and $\bar{y}$ are means, and $\sum$ means "add up over all observations".

## 8. Step-by-step numerical examples

### Example 1: correlation

Five students studied for 2, 4, 6, 8 and 10 hours and scored 50, 55, 65, 70 and 85.

**Step 1. Means.** $\bar{x} = 30/5 = 6$ and $\bar{y} = 325/5 = 65$.

**Step 2. Differences and products.**

| $x$ | $y$ | $x-\bar{x}$ | $y-\bar{y}$ | product | $(x-\bar{x})^2$ | $(y-\bar{y})^2$ |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 50 | -4 | -15 | 60 | 16 | 225 |
| 4 | 55 | -2 | -10 | 20 | 4 | 100 |
| 6 | 65 | 0 | 0 | 0 | 0 | 0 |
| 8 | 70 | 2 | 5 | 10 | 4 | 25 |
| 10 | 85 | 4 | 20 | 80 | 16 | 400 |
| | | | **Sum** | **170** | **40** | **750** |

**Step 3. Divide.** $r = \dfrac{170}{\sqrt{40}\times\sqrt{750}} = \dfrac{170}{173.21} = 0.98$

**Interpretation.** Study time and score rise together almost in a straight line. Five students are far too few to generalize, and correlation does not show that studying *caused* the marks.

### Example 2: is 90% accuracy good?

A clinic tests 1,000 people and 50 have the disease. A model says "healthy" to everyone.

- Correct predictions: 950 healthy people.
- Accuracy: $950/1000 = 95\%$.
- Sick people found: **0 of 50**.

**Interpretation.** A model with 90% accuracy would score *below* this useless one. Always compare with a baseline, and never judge rare events by accuracy alone.

## 9. Algorithm explanation

**K-nearest neighbours (KNN)** is the simplest learning algorithm, so we use it to see overfitting. To predict for a new student:

1. Measure the distance from the new student to every training student.
2. Keep the $k$ closest.
3. Take a vote. The most common label wins. For regression, take the average instead.

There is no real training: KNN just stores the data. That makes it quick to set up and slow to use on large tables.

**When to use it:** small tables, few features, and "similar cases behave alike" is believable. **When not to:** many features, very large data, or columns on different scales that have not been standardized.

## 10. Algorithm pseudocode

```text
KNN-PREDICT(training data X, labels y, new point q, number of neighbours k)
    for each training row i
        distance[i] <- distance between X[i] and q
    nearest <- the k rows with the smallest distance
    return the most common label among y[nearest]
```

## 11. Python implementation

```python
import numpy as np


def knn_predict(X, y, q, k):
    distance = np.sqrt(((X - q) ** 2).sum(axis=1))
    nearest = distance.argsort()[:k]
    labels, votes = np.unique(y[nearest], return_counts=True)
    return labels[votes.argmax()]


X = np.array([[1, 1], [1, 2], [2, 1], [6, 5], [7, 7]])
y = np.array(["stays", "stays", "stays", "leaves", "leaves"])
print(knn_predict(X, y, np.array([2, 2]), k=3))  # stays
```

The library version is `sklearn.neighbors.KNeighborsClassifier`. See [notebook 2](notebooks/02_first_models.ipynb).

## 12. Visual illustrations

![Four scatter plots with nearly identical averages and fitted lines but very different shapes](visualizations/anscombe.png)

*Anscombe's quartet. All four datasets have the same mean, spread, correlation and fitted line. Only a plot shows that they are completely different.*

![Electricity demand and generation in Nepal from 2000 to 2024](visualizations/nepal_electricity.png)

*Real data: Our World in Data, CC BY 4.0. Imports filled the gap until domestic generation caught up.*

## 13. Real-world case study: early warning for student drop-out

| Step | Answer |
|---|---|
| **Problem** | A college wants to know early which students may drop out, so that tutors can offer help |
| **Why it matters** | Dropping out costs the student time and money, and the college loses the chance to help |
| **Target** | `dropped_out` (yes or no), so this is classification |
| **Suitable algorithms** | Logistic regression (easy to explain to tutors) and KNN as a comparison |
| **Baseline** | Always predicting "stays" is right for about 71% of students |
| **Result** | About 75% on validation data, a modest improvement. [Notebook 2](notebooks/02_first_models.ipynb) has the exact figures. |
| **Limitations** | The data is synthetic, and accuracy hides which students were missed |
| **Ethical risk** | A flag could become a label. Tutors may expect less of a flagged student. |
| **Commercial risk** | Acting on wrong flags wastes staff time and can upset families |
| **Deployment** | Re-score each month, show the reasons with each flag, and let a person decide |

## 14. Dataset explanation

| Dataset | Kind | Rows | Used for |
|---|---|---:|---|
| `nepal_energy` | **Real** | 194 | First plots and EDA |
| `nepal_students` | **Synthetic** | 1,200 | EDA, first models, overfitting |
| Iris | **Real** | 150 | One picture of supervised and unsupervised learning |

Sources and licences are in the [dataset catalogue](../docs/dataset-catalog.md).

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md).

## 16. Expected learning outcomes

After the workshop you should have a working Python environment, a finished EDA of one dataset, and a chart that you can use to explain overfitting to someone else.

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| Judging a model on its training data | It measures memory, not learning | Use data the model has not seen |
| Reporting accuracy with no baseline | 95% can be worthless | Always show the baseline too |
| Using the test set many times | It stops being a fair test | Choose with validation data, test once |
| Saying "A causes B" after an EDA | Correlation is not causation | Say "A is associated with B" |
| Skipping plots | Averages hide shape and outliers | Plot every important column |

## 18. Limitations

- **Models assume the future looks like the past.** A model trained before a pandemic may fail during one.
- **Data has gaps.** People missing from the data are invisible to the model.
- **More data does not fix biased data.** It makes the model more confident about the bias.
- **Some questions are not prediction questions.** "What should we do?" also needs values, costs and judgement.

## 19. Critical discussion

**Ethical questions to ask of any project**

1. **Fairness:** who does the model get wrong most often?
2. **Privacy:** did people agree to this use of their data?
3. **Transparency:** can someone affected get an explanation, and appeal?
4. **Accountability:** when it is wrong, who is responsible?

**A Level 7 view.** Breiman (2001) described "two cultures" in modelling. One starts from an assumed model of how the data arose, and values explanation. The other treats that process as unknown, and values accurate prediction. Much of today's debate on explainable AI is the same argument again. As you read this module, notice which culture each algorithm belongs to, and which one a bank, a hospital or an advertiser would need.

*For discussion:* a model predicts drop-out better when it uses family income. Should the college use it? Would your answer change if the only result were an offer of extra support?

## 20. Summary

- Data mining is the process. Machine learning provides many of its tools.
- Supervised learning has answers to learn from. Unsupervised learning looks for structure.
- Classification predicts categories and regression predicts numbers.
- Split the data, compare with a baseline, and use the test set once.
- Overfitting is memorizing. Underfitting is missing the pattern.

## 21. Further reading

- Zaki and Meira (2020), chapter 1, *Data Mining and Analysis*. **[Core]**
- Géron (2019), chapter 1, *The Machine Learning Landscape*. **[Core]**
- Deisenroth, Faisal and Ong (2020), the opening chapters on linear algebra and probability, if you need to refresh your mathematics.
- Breiman, L. (2001) 'Statistical modeling: the two cultures', *Statistical Science*, 16(3), pp. 199-231.
- Anscombe, F. J. (1973) 'Graphs in statistical analysis', *The American Statistician*, 27(1), pp. 17-21.

Full details are in [references](../docs/references.md).

## 22. Self-assessment questions

1. In one sentence each, define data mining, machine learning and deep learning.
2. Is predicting the number of tourists next month classification or regression? Why?
3. A model scores 99% on training data and 70% on validation data. What is happening, and what would you try?
4. Why should you use the test set only once?
5. Give one example where 97% accuracy would be useless.
6. Name two groups of people who could be missing from a dataset of mobile-wallet users in Nepal.

<details>
<summary>Check your answers</summary>

1. Data mining is the process of finding useful patterns in data. Machine learning is learning to do a task from examples. Deep learning is machine learning with many-layered neural networks.
2. Regression, because the target is a number that can be averaged.
3. Overfitting. Try a simpler model, more data, fewer features or regularization.
4. Each time you adjust a model after seeing the test score, the test set influences the model, and its score becomes too optimistic.
5. Detecting a disease or fraud that affects fewer than 3% of cases.
6. For example, people without smartphones, and people in areas with poor network coverage. Older people and those without bank accounts are also likely to be under-represented.

</details>
