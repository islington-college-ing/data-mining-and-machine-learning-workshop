# Assessment guide

[Course home](../README.md) · [Project guidelines](../capstone-projects/project-guidelines.md) · [Practice questions](../resources/practice-questions.md)

> This page helps you prepare. It is **not** the official brief. Your coursework brief, marking criteria and dates from the college always come first.

## The two assessments

| | Coursework | Examination |
|---|---|---|
| **Weight** | 50% | 50% |
| **What** | A 2,000-word report **and** an application | Unseen paper, 2 hours |
| **When** | Due in Week 13 | Week 15 |
| **Focus** | Apply data mining and machine learning to a real problem | Understand the ideas and apply them to given scenarios |
| **Outcomes** | LO1 to LO6 | LO1 to LO6 (see [Learning Outcomes](learning-outcomes.md)) |

# Part A. Coursework

## A1. A timeline that works

| Weeks | Do this |
|---|---|
| 1 to 3 | Note problems that interest you. Look at two or three possible datasets. |
| 4 | Choose the problem and the dataset. Check the licence. |
| 5 | Write the research question and a one-page plan. Show your tutor. |
| 6 to 7 | Read 8 to 12 papers. Build the baseline. |
| 8 to 9 | Train and compare models. Decide how you will evaluate **before** you see results. |
| 10 | Build the application. |
| 11 | Risks, ethics and limitations. Write the first full draft. |
| 12 | Peer feedback, corrections, rehearse the demonstration. |
| 13 | Submit |

## A2. Find a problem

A good problem has **a decision**, **a person who makes it** and **a cost of being wrong**.

| Weak | Better |
|---|---|
| "Analyze hotel data" | "Help a hotel in Pokhara decide which bookings to confirm by phone, because empty rooms cost money" |
| "Use deep learning on images" | "Sort crop photographs into healthy and diseased, so that a field officer visits the right farms first" |

**Test your idea:** finish this sentence. *"If the model works, [who] will [do what] differently, and it will save or improve [what]."*

## A3. Write the research question

Use this pattern, then cut the words you do not need:

> *To what extent can [method] predict or describe [target] for [population], using [data], compared with [baseline]?*

*Example:* To what extent can tree ensembles predict booking cancellations better than logistic regression, using only facts known on the day of booking?

A good question can be answered with **your** data, can turn out **"no"**, and names a comparison.

## A4. Choose the dataset

| Check | Pass? |
|---|:-:|
| I know who collected it, when and why | ☐ |
| The licence allows my use, and I can cite it | ☐ |
| There are enough rows, and enough of the rare class | ☐ |
| The target is measured **after** the features | ☐ |
| No person can be identified, or I have permission | ☐ |
| I know which groups are missing | ☐ |

Start with the [dataset catalogue](dataset-catalog.md). Synthetic data is fine for practising, but ask your tutor before you use it for assessed work.

## A5. Review the literature

Do not list papers one by one. Compare them.

1. Search Google Scholar with your problem **and** your method.
2. Keep papers that report a comparison. Prefer peer-reviewed sources.
3. Fill in this table as you read.

| Source | Data | Methods | Measure and result | Weakness | What it means for my project |
|---|---|---|---|---|---|
| | | | | | |

4. Write the review from the **last two columns**. The gap you find leads to your question.

## A6. Apply CRISP-DM

| Phase | Evidence to show in the report |
|---|---|
| Business understanding | The decision, the costs, the measure of success |
| Data understanding | Two or three charts that changed what you did |
| Data preparation | Each step and its reason, all inside a pipeline |
| Modelling | A baseline and at least two suitable models |
| Evaluation | Held-out results with their uncertainty, linked back to the decision |
| Deployment | The application, plus monitoring and risks |

Show at least one **loop back**. Real projects have them, and examiners know it.

## A7. Justify the algorithms

"It is popular" is not a reason. Link each choice to your data and your need.

| Your situation | Reason to consider | Reason to avoid |
|---|---|---|
| Must explain each decision | Logistic regression, small tree | Deep network |
| Medium-sized table, mixed columns | Random forest, gradient boosting | Convolutional network |
| Images, and few labels | Transfer learning | Training a deep network from scratch |
| No labels | Clustering, association rules | Any classifier |
| Rare target | Any model with class weights and a chosen threshold | Judging by accuracy |

The [algorithm cheat sheet](../resources/algorithm-cheatsheet.md) helps here.

## A8. Compare fairly

- [ ] The same training and test rows for every model
- [ ] The same effort in tuning, inside cross-validation
- [ ] A baseline in every table
- [ ] The measure fits the decision
- [ ] A spread or interval beside each score
- [ ] The test set was used once
- [ ] A look at **which** cases fail, not only how many

## A9. Assess the risks

Fill in one row for each real risk. Three honest rows beat ten general ones.

| Risk | Type | Who is harmed | Likelihood | Impact | What I would do |
|---|---|---|:-:|:-:|---|
| *Example:* prices change and the model goes stale | Commercial | The business | High | Medium | Check the error each month and retrain |
| *Example:* people without a credit history are always refused | Ethical | New borrowers | Medium | High | Send these cases to a person |

Consider: wrong decisions, stale models, privacy law, unfair treatment, security, dependence on one supplier, cost of running, and loss of trust.

## A10. Structure the report

A suggested split of 2,000 words. Follow your official brief where it differs.

| Section | Words | It must answer |
|---|---:|---|
| Introduction and question | 200 | What decision, for whom, and why now? |
| Related work | 350 | What is known, and what is missing? |
| Data and preparation | 300 | What is it, and what did you change? |
| Methods | 300 | Which models, and why these? |
| Results and comparison | 350 | What happened, and how sure are you? |
| Critical discussion and risks | 350 | What are the limits, and what could go wrong? |
| Conclusion | 150 | What is the answer to the question? |

**Common reasons for losing marks:** code screenshots in place of explanation, accuracy on imbalanced data, no baseline, claims without a source, a discussion that only repeats the results, and risks that could belong to any project.

## A11. Build and show the application

Keep it small. One screen that takes inputs, gives a prediction **and says how sure it is** is enough. [Week 12](../week-12/README.md) has a working Streamlit example to learn from.

A five-minute demonstration:

1. The problem and the user (30 seconds)
2. A normal case (1 minute)
3. A difficult case, and what the application does about it (1 minute)
4. How well it works, with one chart (1 minute)
5. One risk and one next step (1 minute)
6. Questions

Keep a screen recording ready in case the live version fails.

## A12. Academic integrity

- The question, analysis, writing and decisions must be **yours**.
- The examples in this repository show the method. Submitting them, or a lightly changed copy, is plagiarism.
- Cite every dataset, paper and piece of code that you reuse.
- Check the college's rules on AI tools. If they are allowed, say what you used them for. You must be able to explain every line of your code.

# Part B. Examination

## B1. How to prepare

| When | Do this |
|---|---|
| Each week | Answer the three exam-style questions without notes |
| Week 12 | Make a one-page summary of each week. Use the [formula reference](../resources/formula-reference.md). |
| Week 13 to 14 | Do the [practice paper](../resources/practice-questions.md#practice-paper) in two hours, by hand |
| The day before | Read your summaries. Sleep. |

## B2. How to answer

| The question says | It wants |
|---|---|
| **Define** | One or two precise sentences |
| **Explain** | How and why, with an example |
| **Calculate** | The formula, the numbers put in, the result and its **meaning** |
| **Compare** | The same criteria for both. A small table is fine. |
| **Critically evaluate** | Strengths, weaknesses, evidence, and a judgement |
| **Recommend** | A choice, reasons tied to the scenario, and a risk |

**Watch the marks.** A 2-hour paper of 100 marks gives a little over one minute per mark. Six marks deserve about seven minutes and at least three developed points.

## B3. Final checklist

I can, without notes:

- [ ] draw CRISP-DM and say what each phase produces
- [ ] calculate precision, recall, F1 and specificity from four counts
- [ ] do one step of gradient descent
- [ ] do one forward pass through a small network
- [ ] calculate entropy, Gini and information gain
- [ ] do one round of K-Means
- [ ] calculate support, confidence and lift
- [ ] explain what PCA keeps and what it loses
- [ ] explain convolution, pooling and dropout
- [ ] describe two fairness measures and why they can conflict
- [ ] choose an algorithm for a new scenario and defend it
