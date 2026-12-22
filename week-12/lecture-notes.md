# Week 12 lecture notes: Integration, capstone and coursework

[Week 12 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Comparison table](#94-the-methods-of-this-module-side-by-side) · [Case study](#13-real-world-case-study-which-guests-should-we-phone) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Connect the methods of Weeks 1 to 11 in one picture, and choose a method from the question, the data and the decision. (LO1, LO3)
- Take one problem through all six phases of CRISP-DM, and show where you went back. (LO1, LO6)
- Combine two techniques, and prove whether the combination helped. (LO4, LO5)
- Turn a model score into a decision with costs, and say how sure you are. (LO4, LO6)
- Identify the commercial, ethical, technical and legal risks of your own project. (LO2, LO6)
- Present the work, and answer examination questions under time pressure. (LO1 to LO6)

## 2. Introduction

For eleven weeks you studied one group of methods at a time. Real work is not like that. Nobody arrives and says "please use a random forest". They say "too many guests cancel" or "we do not know which patients to call first".

A **capstone** is a project that brings everything together. The difficult part is rarely the algorithm. It is choosing the question, checking the data, comparing honestly, and saying clearly what the result means and what could go wrong.

This week contains no new algorithm. It gives you the habits that connect the old ones.

## 3. Why the topic matters

- **It is how you will be assessed.** The coursework asks for a report and an application. The examination gives you scenarios and asks you to choose and defend.
- **It is how employers judge you.** A small project that supports a decision says more than a long list of algorithms.
- **Most projects fail outside the model.** Common causes are a vague question, a leak in the data, or a result that nobody can act on.
- **Wrong models cost money and hurt people.** Someone must think about that before launch, and it is you.

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Capstone** | A final project that joins all the skills of a course | The booking project below |
| **Research question** | One question that your data can answer, and that could be answered "no" | "To what extent can ...?" |
| **Decision** | What someone will do differently because of the model | Phone this guest or not |
| **Baseline** | The simple method that you must beat | The rule in use today |
| **Policy** | A rule that turns a score into an action | "Phone the 50 highest" |
| **Expected gain** | The average result if you made the same choice many times | Rs 615 |
| **Break-even point** | The value at which an action neither wins nor loses | A probability of 10% |
| **Sensitivity analysis** | Changing an assumption to see whether the answer changes | A save rate of 10% in place of 25% |
| **Reproducible** | Someone else gets the same result from your files | Fixed seeds and saved versions |
| **Ablation** | Removing one part to see what it was worth | With and without segments |
| **Commercial risk** | A way in which the project can lose money or trust | Prices change and the model does not |
| **Stakeholder** | Anyone who uses the model or is affected by it | Manager, reception team, guest |

## 5. Theoretical explanation

### 5.1 One process, not twelve topics

[Week 2](../week-02/lecture-notes.md) introduced CRISP-DM, the standard process for data mining (Wirth and Hipp, 2000). Everything since then belongs to one of its phases.

```mermaid
flowchart LR
    B["Business understanding<br/>Weeks 1, 2, 11"] --> U["Data understanding<br/>Weeks 1, 2, 6, 9"]
    U --> P["Data preparation<br/>Weeks 2, 9"]
    P --> M["Modelling<br/>Weeks 3 to 7, 10, 11"]
    M --> E["Evaluation<br/>Weeks 3, 8"]
    E --> D["Deployment<br/>Weeks 11, 12"]
    E -->|"not good enough"| B
    U -->|"the data cannot answer this"| B
    M -->|"prepare it differently"| P
```

The arrows that go **back** are not failures. They show that you learned something. In the worked capstone, the evaluation showed that the first statement of the problem was incomplete. That discovery was worth more than any extra decimal of accuracy.

### 5.2 From a problem to a research question

A usable question has five parts: a **method** or comparison, a **target**, a **population**, some **data** and a **baseline**.

> *To what extent can [method] predict [target] for [population], using [data], compared with [baseline]?*

Test it with three checks:

1. **Can the answer be "no"?** If not, it is not a question.
2. **Who will act on the answer?** If nobody will, choose another problem.
3. **Can your data answer it?** The target must be measured, and every feature must be known **before** the decision.

### 5.3 Choosing the method

Start from the question, not from the algorithm.

```mermaid
flowchart TD
    A["What do you need?"] --> B{"Do you have a<br/>known answer to learn from?"}
    B -->|"No"| C{"What are you looking for?"}
    C -->|"Groups"| C1["K-Means, hierarchical, DBSCAN<br/>Week 6"]
    C -->|"Things that go together"| C2["Apriori, FP-Growth<br/>Week 7"]
    C -->|"A simpler view"| C3["PCA, t-SNE<br/>Week 9"]
    C -->|"Strange cases"| C4["DBSCAN noise, Isolation Forest<br/>Weeks 6 and 11"]
    B -->|"Yes, a number"| R["Linear regression first,<br/>then tree ensembles<br/>Weeks 3 and 5"]
    B -->|"Yes, a class"| K{"What kind of data?"}
    K -->|"A table"| K1["Logistic regression first,<br/>then tree ensembles<br/>Weeks 3 and 5"]
    K -->|"Images"| K2["Transfer learning or a CNN<br/>Weeks 10 and 11"]
    K -->|"Text or sequences"| K3["TF-IDF with a linear model first,<br/>then recurrent or pretrained networks<br/>Weeks 10 and 11"]
```

The word "first" matters. A simple model gives you a baseline, finds errors in the data, and sometimes turns out to be enough.

Four more questions decide between the candidates: Must every decision be **explained**? How many **labelled rows** are there? How fast must the **answer** come? Who will **maintain** it?

### 5.4 Combining techniques

Some projects join two methods:

| Combination | What the first method gives | Risk |
|---|---|---|
| Clustering, then classification | Segments as new features, or one model per segment | The classifier already has the same facts |
| PCA, then a classifier | Fewer, uncorrelated columns | Small components can hold the signal |
| Association rules, then recommendation | A list of related products | Popular items win every time |
| Anomaly detection beside a classifier | Catches cases that have no labels yet | Many false alarms |
| Text features, then a tree ensemble | Words and numbers in one model | Thousands of columns |

A combination is an **idea to test**, not an improvement by itself. Test it with an **ablation**: the same folds, once with the extra step and once without. The first method must also be fitted inside each training fold. K-Means fitted on all rows has seen the test rows, even though it never saw the labels.

In the worked capstone, guest segments changed the cross-validated ROC-AUC from 0.756 to 0.755. They added nothing, and the report says so.

### 5.5 Comparing fairly

[Week 8](../week-08/lecture-notes.md) gave the tools. In a project they become five promises:

1. The same folds for every model.
2. The same effort in tuning.
3. At least one baseline that a person could use without a computer.
4. A spread or an interval beside every score.
5. The test set is opened **once**, at the end.

When two models are tied, choose the one that is easier to explain, cheaper to run and easier to repair.

### 5.6 From a score to a decision

A model that predicts well does nothing until someone acts. A **policy** turns the score into an action. Three policies cover most projects:

| Policy | Use it when |
|---|---|
| Act above a threshold | Each action has the same cost and the same value |
| Act when the expected gain is positive | The value differs from case to case |
| Act on the best *k* cases | People or time are limited |

Always put "act on nobody", "act on everybody" and "do what we do today" in the same table. In the worked capstone, "phone everybody" was almost as good as the model in rupees. That surprising row changed the question from *whom should we phone?* to *whom should we phone first, if there is time for 50 calls?*

### 5.7 Uncertainty and reproducibility

A single test score is one draw from many possible ones. Report an interval, for example with the bootstrap from Week 8.

A result that nobody can repeat is not a result. Kapoor and Narayanan (2023) collected errors in published studies from many research fields and found that data leakage was widespread and often made models look much better than they were. Protect your own project:

- [ ] The notebook runs from top to bottom in a new session.
- [ ] Random seeds are fixed, and the main result does not depend on one lucky seed.
- [ ] The versions of the libraries are saved.
- [ ] The raw data is never changed by hand.
- [ ] Every preparation step is inside the pipeline.

### 5.8 A small application

The application is the last mile. It needs one screen, and it should do five things:

1. Accept only the inputs that are known at the moment of the decision.
2. Give a **probability** or a range, not only a verdict.
3. Show the main reasons in plain words.
4. **Warn** when the input is unlike the training data.
5. Say what the tool must not be used for.

The example in [`app/app.py`](app/app.py) does this in about 110 lines. Sculley and others (2015) point out that in a real system the model is only a small part of the code. The rest collects data, checks it, serves predictions and watches them.

### 5.9 Commercial risk

Commercial risk is any way in which the project can lose money, customers or trust. It is one of the Learning Outcomes, so treat it as seriously as accuracy.

| Risk | A question to ask |
|---|---|
| **The benefit is assumed** | Which number in my business case did nobody measure? |
| **The world changes** | What would make last year's data misleading? |
| **The model changes behaviour** | Will people act differently because of it? |
| **Hidden costs** | Who will label data, retrain and answer complaints? |
| **Dependence** | What happens if the supplier raises the price or closes? |
| **Legal** | Do we have permission to use this data for this purpose? |
| **Reputation** | How would this decision look in a newspaper? |

Write each risk with its **likelihood**, its **impact**, the **action** you will take and the **person** responsible. Then state a **switch-off rule**: the measurable event that makes you stop using the model.

### 5.10 Writing the report

A report answers one question. Each section has one job, and the [assessment guide](../docs/assessment-guide.md#a10-structure-the-report) suggests how many words to spend on each.

The discussion is where Master's work shows. Compare these two sentences:

| Describes | Evaluates |
|---|---|
| "The random forest had an AUC of 0.735, lower than logistic regression with 0.756." | "The forest was weaker in all five folds. With 2,250 training rows and mostly simple effects, its flexibility had little to find and added variance. More rows could change this, so the result holds for this size of hotel group, not for every hotel." |

The second one gives a reason, a limit, and a condition under which the conclusion would change.

### 5.11 Presenting

You have about five minutes. Use this order: the decision, the answer, one chart as evidence, one risk, the next step. Put the answer in the **title** of each slide: "The model keeps more money than today's rule" is better than "Results".

For questions, use three steps: repeat the question in your own words, answer in one sentence, then give the evidence. "I do not know, and this is how I would find out" is a good answer.

### 5.12 Answering in the examination

The paper gives scenarios. For each one, use the same short plan:

1. **Task:** is it regression, classification, clustering, association or something else?
2. **Data:** what is special (size, missing values, rare class, text)?
3. **Method:** a simple first choice, a stronger alternative, and a reason tied to the scenario.
4. **Measure:** the one that fits the decision.
5. **Risk:** one that belongs to this scenario.

For calculations, write the formula, put in the numbers, give the result and say **what it means**. A correct method with a small arithmetic error still earns marks. A bare number may not. The [practice paper](../resources/practice-questions.md#practice-paper) has questions of each type.

## 6. Mathematical foundations

### 6.1 Expected gain of one action

Suppose an action costs $c$. If the bad event was going to happen, the action prevents it with probability $s$ and then saves the value $v$. The model gives the probability $p$ of the bad event. The expected gain is

$$G = p \times s \times v - c$$

Act when $G \gt 0$. Solving for $p$ gives the break-even probability:

$$p^{*} = \frac{c}{s \times v}$$

This is the cost-based threshold of [Week 8](../week-08/lecture-notes.md) with one change: the threshold **depends on the case**, because $v$ does.

The formula multiplies by $p$, so $p$ must be a true probability and not only a good ranking. That is why the worked capstone draws a calibration chart and reports the **Brier score**:

$$\text{BS} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i)^2$$

It is the mean squared error of the probabilities. Zero is perfect.

### 6.2 Value of a policy

For a set of cases $A$ that the policy acts on, the measured net gain on test data is

$$V(A) = \sum_{i \in A} (s \times v_i \times y_i) - c \times \lvert A \rvert$$

Here $y_i = 1$ if the event really happened. Two policies with the same number of actions can be compared directly, because they use the same amount of staff time.

### 6.3 Is the difference real?

Compare two models on the same $k$ folds. Take the difference $d_j$ in each fold, then its mean $\bar{d}$ and its standard deviation $s_d$. The simple standard error is $s_d / \sqrt{k}$. It is **too small**, because the training sets of the folds overlap. Nadeau and Bengio (2003) proposed a correction:

$$\text{SE} = s_d\sqrt{\frac{1}{k} + \frac{n_{\text{test}}}{n_{\text{train}}}}$$

With five folds, $n_{\text{test}}/n_{\text{train}} = 1/4$, so the corrected value is $\sqrt{0.2 + 0.25}/\sqrt{0.2} = 1.5$ times the simple one.

### 6.4 Testing the assumption with an experiment

The save rate $s$ is a guess until somebody measures it. Choose guests at random, phone half of them and compare the cancellation rates $p_1$ (no call) and $p_2$ (call). To detect the difference with 95% confidence and 80% power, each group needs about

$$n = \frac{(1.96 + 0.84)^2\,[\,p_1(1-p_1) + p_2(1-p_2)\,]}{(p_1 - p_2)^2}$$

## 7. Important formulas

| Formula | What it calculates | When to use it |
|---|---|---|
| $G = p\,s\,v - c$ | Expected gain of acting on one case | Each case has a different value |
| $p^{*} = c / (s\,v)$ | Break-even probability | To explain the policy to a manager |
| $V(A) = \sum_{A} s\,v_i\,y_i - c\,\lvert A \rvert$ | Net gain of a policy on test data | To compare policies in money |
| $\text{BS} = \frac{1}{n}\sum(p_i-y_i)^2$ | Error of the probabilities | Before you use $p$ in a money formula |
| $\text{SE} = s_d\sqrt{1/k + n_{\text{test}}/n_{\text{train}}}$ | Uncertainty of a fold-by-fold difference | To compare two models with cross-validation |
| $n = (1.96+0.84)^2[\ldots]/(p_1-p_2)^2$ | People needed in each group | To plan an experiment |

All the formulas of the module are in the [formula reference](../resources/formula-reference.md).

**Symbols:** $p$ is a predicted probability, $s$ the save rate, $v$ the value of the case, $c$ the cost of the action, $y$ the true outcome (0 or 1), $A$ the set of cases that we act on, $\lvert A \rvert$ how many there are, $d$ a difference between two models in one fold, $k$ the number of folds and $n$ a number of rows or people.

## 8. Step-by-step numerical examples

### Example 1: phone this guest?

A booking is worth Rs 9,000 and the model says $p = 0.30$. A call costs Rs 60, and we assume that it saves one cancellation in four.

$$G = 0.30 \times 0.25 \times 9{,}000 - 60 = 675 - 60 = 615$$

**Meaning:** if you phoned many guests like this one, you would gain Rs 615 each on average. Phone them.

The break-even probability is $60 / (0.25 \times 9{,}000) = 0.027$. For a cheap room of Rs 1,200 it is $60 / (0.25 \times 1{,}200) = 0.20$. The same probability can mean "phone" for one guest and "do not phone" for another.

### Example 2: how wrong can the guess be?

In the worked capstone, phoning all 750 test guests keeps a net Rs 632,682.5 with a save rate of 0.25. The calls cost $750 \times 60 = 45{,}000$. So the saved value before costs is Rs 677,682.5, and the total value of the cancelled bookings is

$$677{,}682.5 / 0.25 = 2{,}710{,}730$$

Phoning everybody breaks even when $s \times 2{,}710{,}730 = 45{,}000$, which gives $s = 0.017$.

**Meaning:** the conclusion "a call is worth it" survives even if a call saves only 2 guests in 100. The guess of 25% is weak, but this conclusion does not depend on it. The **size** of the gain does.

### Example 3: is the forest really worse?

ROC-AUC of the random forest minus logistic regression, in five folds:

$$d = [-0.019,\ -0.016,\ -0.014,\ -0.022,\ -0.032]$$

1. Mean: $\bar{d} = -0.103 / 5 = -0.0206$.
   *(The notebook prints -0.0209, because it does not round the five values first.)*
2. Standard deviation (dividing by $k-1 = 4$): $s_d = 0.0071$.
3. Corrected standard error: $0.0071 \times \sqrt{1/5 + 1/4} = 0.0071 \times 0.671 = 0.0047$.
4. Ratio: $-0.0206 / 0.0047 = -4.3$. With 4 degrees of freedom, a ratio beyond 2.78 is significant at the 5% level.

**Meaning:** on this dataset the forest is worse by more than luck explains. The average difference is still small: two points of AUC.

### Example 4: plan the experiment

About 31% of guests cancel. If a call saves one in four, the rate falls to $0.31 \times 0.75 = 0.2325$.

$$n = \frac{7.84 \times (0.31 \times 0.69 + 0.2325 \times 0.7675)}{(0.31 - 0.2325)^2} = \frac{7.84 \times 0.3923}{0.00601} \approx 512$$

**Meaning:** about 512 guests in each group. A hotel group that receives 250 bookings a month needs about four months. If the true save rate is lower, it needs far more guests.

## 9. Algorithm explanation

### 9.1 The capstone as a procedure

1. **Write the decision, the user and the costs.** Stop if you cannot.
2. **Write the research question and the measure of success.**
3. **Check the data:** source, licence, target, leakage, missing groups.
4. **Split** the data. Keep the test part closed.
5. **Build two baselines:** the simplest possible, and the rule in use today.
6. **Build a pipeline** for each candidate model.
7. **Compare** with the same folds. Test any combination with an ablation.
8. **Choose the policy** using training data only.
9. **Open the test set once.** Report the score, an interval, the money and the groups.
10. **Ask what surprised you.** If the question was wrong, go back to step 1 and say so.
11. **List the risks, the monitoring plan and the switch-off rule.**
12. **Build the application and present.**

### 9.2 Choosing between tied models

If the difference is smaller than its uncertainty, compare the models in this order: can the decision be explained, how long does a prediction take, how often must it be retrained, and who can repair it?

### 9.3 Sensitivity analysis

Take each assumed number. Halve it and double it. Calculate the result again. If the **decision** changes, that assumption must be measured before launch. If only the **size** of the gain changes, say so and continue.

### 9.4 The methods of this module, side by side

| Method | Week | Output | Good measure | Training time | Interpretable? | Needs scaling? | Works well when | Main limit |
|---|:-:|---|---|---|---|:-:|---|---|
| Linear regression | 3 | Number | RMSE, MAE, $R^2$ | Very short | High | For penalties | Effects are roughly straight | Misses curves unless you add them |
| Logistic regression | 3 | Probability | AUC, recall, log loss | Very short | High | Yes | Reasons are required | Straight boundary |
| Neural network (MLP) | 4 | Either | Depends on task | Medium to long | Low | Yes | Many rows, complex patterns | Tuning, and it can memorize |
| Decision tree | 5 | Either | Same as above | Very short | High when small | No | Rules must be readable | Unstable |
| Random forest | 5 | Either | Same as above | Short to medium | Medium | No | Medium tables, little tuning | Large to store |
| Boosting, XGBoost | 5 | Either | Same as above | Medium | Medium | No | The best score on a table matters | More settings to tune |
| K-Means | 6 | Groups | Silhouette, stability | Short | Medium | Yes | Round groups of similar size | You choose *k* |
| Hierarchical | 6 | A tree of groups | Silhouette, dendrogram | Long for many rows | High | Yes | Small data, nested groups | Poor scalability |
| DBSCAN | 6 | Groups and noise | Silhouette with care | Medium | Medium | Yes | Odd shapes, outliers | One density for all |
| Apriori, FP-Growth | 7 | Rules | Lift, leverage, new data | Depends on support | High | No | Baskets and sets of events | Too many rules |
| PCA | 9 | Fewer columns | Variance kept | Short | Medium | Yes | Correlated columns | Straight directions only |
| t-SNE | 9 | A map | Your eyes, with care | Long | Low | Yes | Exploring | Sizes and distances mislead |
| CNN | 10 | Usually a class | Accuracy, F1 | Long | Low | Yes | Images | Many labels needed |
| RNN, LSTM | 10 | A value or a class | Depends on task | Long | Low | Yes | Order matters | Slow, and simple models can match it |
| Transfer learning | 11 | Usually a class | Accuracy, F1 | Medium | Low | Yes | Few labels, related task | Depends on the old data |

Measured on the hotel bookings of the capstone (synthetic, 2,250 training rows, 5 folds, [notebook 2](notebooks/02_worked_capstone.ipynb)):

| Model | ROC-AUC | Std between folds | Brier score | Fit time (s) |
|---|---:|---:|---:|---:|
| Logistic regression | 0.756 | 0.019 | 0.177 | 0.04 |
| Logistic regression with segments | 0.755 | 0.018 | 0.177 | 0.04 |
| Random forest | 0.735 | 0.019 | 0.183 | 0.31 |
| Gradient boosting | 0.746 | 0.014 | 0.181 | 0.17 |

The most flexible models did not win. This is one dataset, and the data was generated with additive effects, so do not turn it into a general rule.

## 10. Algorithm pseudocode

```text
FUNCTION capstone(decision, data, costs)
    question <- write_question(decision)
    IF target or any feature is not known at the right time THEN return "change the question"

    train, test <- split(data)                       # test stays closed
    candidates <- [do_nothing, rule_used_today, simple_model, stronger_model]

    FOR each model in candidates that learns
        scores[model] <- cross_validate(pipeline(model), train, same_folds)
    IF best is not clearly better than simple_model THEN chosen <- simple_model
    ELSE chosen <- best

    fit chosen on train
    FOR each case in test
        p <- chosen.probability(case)
        act[case] <- (p * save_rate * value[case] - action_cost > 0)

    report money(act), money(rule_used_today), money(everybody), bootstrap intervals
    report the share of each group that is acted on
    IF a simple rule is as good as the model THEN go back to the question
    RETURN application, risks, monitoring plan, switch_off_rule
```

## 11. Python implementation

A policy with a different threshold for each case takes only a few lines:

```python
import numpy as np

CALL_COST, SAVE_RATE = 60, 0.25
gain = p_test * SAVE_RATE * test["booking_value"].to_numpy() - CALL_COST

phone_if_it_pays = gain > 0                     # no limit on staff time
best_50 = np.argsort(-gain)[:50]                # only 50 calls are possible
```

An ablation inside a pipeline, so that K-Means never sees the validation rows:

```python
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

segments = make_pipeline(StandardScaler(), KMeans(4, n_init=10, random_state=42))
with_segments = make_column_transformer(
    (StandardScaler(), numbers),
    (OneHotEncoder(handle_unknown="ignore"), labels),
    (segments, numbers),                        # adds the distance to each centre
)
```

The complete code is in [notebook 2](notebooks/02_worked_capstone.ipynb). Start your own project from the [template](notebooks/01_capstone_template.ipynb).

**How to read the output.** `gain` is in rupees, so you can explain it to a manager. Sort by it, and the first rows are tomorrow's call list.

## 12. Visual illustrations

![Three bar charts of the share of cancelled bookings by days booked ahead, deposit and channel](visualizations/capstone_eda.png)

*Charts that changed the plan. Lead time and deposit matter, so the manager's rule is a serious opponent.*

![Line chart of money kept as more guests are phoned, for the model, random calls and the manager's rule](visualizations/capstone_gain.png)

*Read this chart from left to right. The steep start shows the value of choosing well. The end shows that the choice no longer matters when you phone everybody.*

![Calibration chart with points close to the diagonal](visualizations/capstone_calibration.png)

*The points lie near the line, so the probabilities can be used in the money formula.*

## 13. Real-world case study: which guests should we phone?

> The data is **synthetic** and the costs are **assumptions**. The method is real.

**Problem.** Guests of a small hotel group cancel late, and rooms stay empty. Reception phones everyone who booked more than 60 days ahead without a deposit.

**What the project did.** It predicted cancellations from facts known on the day of booking, compared four models, and turned the best one into a call list.

| Policy on 750 test bookings | Calls | Precision | Net gain (Rs) |
|---|---:|---:|---:|
| Phone nobody | 0 | | 0 |
| Manager's rule | 87 | 0.64 | 147,555 |
| Most expensive bookings, no model | 87 | 0.33 | 223,175 |
| Model, same number of calls | 87 | 0.60 | 287,378 |
| Phone everybody | 750 | 0.31 | 632,683 |
| Model, every call that should pay | 704 | 0.33 | 634,918 |

**What the table teaches:**

1. The manager's rule is the most **precise**, and it still earns less. Precision was the wrong measure for this decision.
2. A rule with no machine learning at all beats the manager's rule. An honest report says this before the examiner does.
3. The model beats that second rule too, but the 95% interval of the difference runs from about -1,200 to 123,000 rupees. The gain is likely, not certain.
4. When calls are this cheap, the best policy is to phone nearly everyone. The real limit was staff time, and the first version of the problem did not mention it.

**Recommendation.** Use the model to put the daily call list in order. Measure the save rate with a random half for a few months. Stop if the monthly AUC falls below 0.65 or if guests complain.

## 14. Dataset explanation

| Dataset | Kind | Rows | Used for |
|---|---|---:|---|
| `hotel_bookings` | **Synthetic** | 3,000 | Worked capstone and application |
| `nepal_students` | **Synthetic** | 1,200 | Example inside the template |

For your own project, begin with the [dataset catalogue](../docs/dataset-catalog.md) and the case studies for [Nepal](../capstone-projects/nepal-case-studies/README.md) and the [world](../capstone-projects/global-case-studies/README.md). Synthetic data is good for practice. Ask your tutor before you use it in assessed work.

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md). The [project guidelines](../capstone-projects/project-guidelines.md) hold the self-assessment sheet and the peer feedback form.

## 16. Expected learning outcomes

After the workshop you should have a one-page project plan, a running copy of the template with your own question, peer feedback on your idea, and a list of the examination topics that you still need to revise.

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| Starting from an algorithm | You look for a problem that fits your tool | Start from a decision |
| No baseline from real life | You cannot say what the model adds | Include today's rule and one more simple rule |
| Reporting only the best run | Luck looks like skill | Report all runs, with a spread |
| Opening the test set many times | You fit your choices to it | Decide everything with training data |
| Adding a method to look advanced | It adds risk and no value | Keep it only if an ablation supports it |
| Hiding a disappointing result | The reader cannot trust the rest | Explain what it teaches |
| Risks that fit any project | They show that you did not think | Name the person, the event and the action |
| A discussion that repeats the results | It earns few marks | Give reasons, limits and conditions |
| An application with no warning | People trust it with strange inputs | Check the range, and show the uncertainty |

## 18. Limitations

- **A class project is small.** Real projects need data agreements, security, support and time. A notebook does not show these.
- **Costs are often guesses.** A money result is only as good as its weakest assumption.
- **One test split is one draw.** An interval helps, but data from another year or another hotel would teach you more.
- **CRISP-DM says little about teams, monitoring and ethics.** Add them yourself (Schröer, Kruse and Marx Gómez, 2021, found that most of the studies they reviewed do not foresee a deployment phase).

## 19. Critical discussion

**Prediction is not the same as effect.** The model predicts who will cancel. The hotel needs to know **whose decision a call will change**. These may be different people. A guest who has already booked elsewhere has a high risk and cannot be saved. A model of the effect of the call is called an **uplift model**, and it needs data from a random experiment. Until then, "expected gain" assumes that every guest reacts in the same way. This assumption is the weakest part of the worked capstone, and no accuracy score can reveal it.

**The measure shapes the behaviour.** If the reception team is rewarded for precision, they will phone only the most obvious cases. If it is rewarded for money, guests in cheap rooms get no attention. Neither is neutral. Decide who should make this choice, and write it down.

**Who is left out?** The share of guests phoned was similar for the three guest types. That is a good sign and not a proof. Small groups give unstable numbers, and nobody recorded, for example, whether a guest has difficulty with English on the phone. [Week 11](../week-11/lecture-notes.md#19-critical-discussion) discusses fairness measures and their conflicts.

**When is "no machine learning" the right answer?** In the worked example a simple sort by price captured much of the gain. A fair recommendation could be: start with the sort tomorrow, collect data, and add the model later if it proves its value. Technical debt is real. Sculley and others (2015) describe how the long-term cost of maintaining machine learning systems can grow beyond the cost of building them.

**Can we trust published results?** Leakage affects researchers as well as students (Kapoor and Narayanan, 2023). When you review the literature for your coursework, ask of each paper: What was the baseline? Could information have leaked? Is the data available? A critical review of five papers is worth more than a list of twenty.

## 20. Summary

- Start from a decision, a person and a cost.
- Every method of this module belongs to a phase of one process, and the process goes back as well as forward.
- Simple first. A complicated method must earn its place in an ablation.
- Compare with the rule used today, and with one more simple rule.
- Turn scores into money or another real unit, and show the uncertainty.
- Test your assumptions: some change the decision, others only the size of the gain.
- Name risks that belong to your project, and a rule for switching off.
- A clear "it did not help" is a good result.

## 21. Further reading

- Géron (2019), chapter 2, *End-to-End Machine Learning Project*, and appendix B, *Machine Learning Project Checklist*. **[Core]**
- Zaki and Meira (2020), chapter 22, *Classification Assessment*. **[Core]**
- Kapoor, S. and Narayanan, A. (2023) 'Leakage and the reproducibility crisis in machine-learning-based science', *Patterns*, 4(9), 100804.
- Mitchell, M. and others (2019) 'Model cards for model reporting', *Conference on Fairness, Accountability, and Transparency*, pp. 220-229.
- Nadeau, C. and Bengio, Y. (2003) 'Inference for the generalization error', *Machine Learning*, 52, pp. 239-281.
- Schröer, C., Kruse, F. and Marx Gómez, J. (2021) 'A systematic literature review on applying CRISP-DM process model', *Procedia Computer Science*, 181, pp. 526-534.
- Sculley, D. and others (2015) 'Hidden technical debt in machine learning systems', *Advances in Neural Information Processing Systems 28*, pp. 2503-2511.
- Wirth, R. and Hipp, J. (2000) 'CRISP-DM: towards a standard process model for data mining', *4th International Conference on the Practical Applications of Knowledge Discovery and Data Mining*, pp. 29-39.

Full details are in [references](../docs/references.md).

## 22. Self-assessment questions

1. Rewrite "analyze hospital data" as a research question with a decision, a target and a baseline.
2. A call costs Rs 80, saves one case in five, and the case is worth Rs 4,000. Above what probability should you act?
3. Your friend adds K-Means segments to a classifier and fits K-Means on the whole table first. What is wrong, and how do you repair it?
4. The most precise policy earned the least money. How is that possible?
5. Two models differ by 0.004 in ROC-AUC, and the standard deviation between folds is 0.02. What do you choose, and why?
6. What is the difference between predicting who will leave and predicting whom a phone call will keep?
7. Give one risk that belongs to a maize yield model and would make no sense for a hotel.

<details>
<summary>Check your answers</summary>

1. Example: "To what extent can missed appointments at a district hospital be predicted from booking facts, compared with phoning every patient who missed the last one?" The decision is whom to remind.
2. $80 / (0.2 \times 4{,}000) = 0.10$.
3. K-Means has seen the validation rows, so the folds are no longer independent. Put the scaler and K-Means inside the pipeline, so that they are fitted again in each training fold.
4. It chose cases that were certain but cheap. Precision counts cases, not their value.
5. The simpler or easier to explain model. The difference is smaller than its uncertainty.
6. The first is a prediction. The second is an effect, and you can learn it only from data where some people were phoned at random.
7. Example: the training seasons contain no severe drought, so the model may promise a harvest in the year when farmers most need a warning.

</details>
