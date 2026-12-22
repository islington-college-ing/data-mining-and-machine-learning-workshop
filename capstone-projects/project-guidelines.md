# Capstone project guidelines

[Course home](../README.md) · [Nepal case studies](nepal-case-studies/README.md) · [Global case studies](global-case-studies/README.md) · [Assessment guide](../docs/assessment-guide.md) · [Week 12](../week-12/README.md)

The capstone brings all twelve weeks together. You take one real problem from question to working application. It is also practice for your coursework.

## What you produce

| Item | Size | Shows |
|---|---|---|
| A notebook | Runs from top to bottom | The full CRISP-DM process |
| A small application | One screen | A prediction and its uncertainty |
| A one-page summary | 400 words | The answer, for a manager with no technical background |
| A presentation | 5 minutes, then questions | That you understand your own work |

## The steps

```mermaid
flowchart LR
    A["1. Choose a decision"] --> B["2. Check the data"] --> C["3. Build a baseline"] --> D["4. Compare models"] --> E["5. Evaluate for the decision"] --> F["6. List the risks"] --> G["7. Build the application"] --> H["8. Present"]
    E -->|"not good enough"| B
```

1. **Choose a decision.** Start from a [case study](nepal-case-studies/README.md) or your own idea. Write who decides, what, and what a mistake costs.
2. **Check the data.** Use the [checklist in the assessment guide](../docs/assessment-guide.md#a4-choose-the-dataset).
3. **Build a baseline first.** It may take ten minutes and it saves you from fooling yourself later.
4. **Compare at least two suitable models**, tuned inside cross-validation.
5. **Evaluate for the decision.** Choose the measure and the threshold from the costs.
6. **List the risks**, commercial and ethical, with an action for each.
7. **Build the application** and test it with a strange input.
8. **Present**, and answer questions.

Start from the [capstone template notebook](../week-12/notebooks/01_capstone_template.ipynb), and look at the [worked example](../week-12/notebooks/02_worked_capstone.ipynb) when you are stuck.

## Combining techniques

Strong projects often join two methods. Some ideas:

| Combination | Example |
|---|---|
| Clustering, then classification | Segment shoppers, then predict churn in each segment |
| PCA, then a classifier | Compress sensor readings before predicting failure |
| Association rules, then recommendation | Turn basket rules into shelf suggestions |
| Text features, then a tree ensemble | Combine review text with booking details |
| Anomaly detection beside a classifier | Catch new types of fraud that have no labels yet |

Use a second method only if it helps the decision. Show the result **with and without** it.

## Working in a group

- Give each person one phase to lead and another to check.
- Keep one shared notebook that always runs.
- Record who did what. You will be asked.

## Self-assessment

Score each line from 0 (missing) to 3 (excellent). This is a guide for improvement, not the official marking scheme.

| Question | 0 to 3 |
|---|:-:|
| Is there a clear decision, user and cost? | |
| Would someone else get the same results from my notebook? | |
| Is every preparation step inside the pipeline? | |
| Is there a baseline in every comparison? | |
| Does the measure match the decision? | |
| Do I show uncertainty? | |
| Do I discuss who the model fails? | |
| Are the risks specific to this project? | |
| Can a manager understand my one-page summary? | |
| Could I explain every line of code? | |

**24 or more:** ready to present. **15 to 23:** fix the lowest rows first. **Below 15:** go back to step 1 and make the problem smaller.

## Peer feedback form

Give this to another group after their presentation.

| | |
|---|---|
| The decision they support is... | |
| The most convincing evidence was... | |
| One result I would double-check is... | |
| One risk they did not mention is... | |
| One thing I will copy in my own project is... | |
