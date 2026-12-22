# Case study: predicting loan default

> **Synthetic data.** The loans were invented by a program for teaching. Nothing here describes real borrowers or real lenders in Nepal.

**Task:** binary classification · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

A lender receives a loan application and must decide: approve, refuse, or ask for more information. It wants an estimate of the chance that the loan will not be repaid.

## Why it matters

A loan that fails costs the lender money, and can cost the family its land or gold. A good applicant who is refused loses a chance, and the lender loses a customer. Both mistakes matter, and they do not cost the same.

## Available data

`load("nepal_loans")`: 4,000 synthetic applications with 12 features. Income, years in work and collateral have some gaps. Real lenders would also have a credit bureau report and account history.

There is one gap that no code can fill. Lenders only learn what happened to loans they **approved**. People who were refused have no outcome. This is called **reject inference**, and it makes a model look better than it is.

## Features and target

- **Target:** `default` (1 = not repaid).
- **Features:** income, loan amount, monthly instalment as a share of income, late payments, collateral, purpose, work and province.
- **Leave out:** anything known only after approval, such as the number of reminders sent.

## Suitable algorithms and why

| Algorithm | Why |
|---|---|
| **Logistic regression** (first choice) | Gives a probability, and each weight can be explained to an applicant |
| Decision tree or forest | Finds combinations, such as a high instalment and no collateral |
| Gradient boosting | Often the most accurate on tables, and the hardest to explain |

Start with the simple model. Move on only if a more complex one is clearly better **and** you can explain its refusals.

## Implementation

Full versions: [Week 3, logistic regression](../../week-03/notebooks/03_logistic_regression.ipynb), [Week 5, random forest](../../week-05/notebooks/02_bagging_and_random_forest.ipynb) and [Week 11, explainability and fairness](../../week-11/notebooks/01_explainability_and_fairness.ipynb).

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dmml.datasets import load

loans = load("nepal_loans")
X, y = pd.get_dummies(loans.drop(columns="default"), dtype=float), loans["default"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
risk = model.predict_proba(X_test)[:, 1]
print(f"ROC-AUC {roc_auc_score(y_test, risk):.3f}, default rate {y_test.mean():.3f}")
# Assumed: a bad loan loses 4 units, a good customer refused loses 1 unit
for limit in (0.0, 0.2, 0.5, 1.01):
    ok = risk < limit
    cost = (4 * (ok & (y_test == 1)) + (~ok & (y_test == 0))).mean()
    print(f"approve if risk < {limit:4.2f}: {ok.mean():4.0%} approved, cost per applicant {cost:.3f}")
weights = pd.Series(model[-1].coef_[0], X.columns)
print(weights[weights.abs().nlargest(5).index].round(2).to_string())
```

**Output when we ran it:**

```text
ROC-AUC 0.784, default rate 0.254
approve if risk < 0.00:   0% approved, cost per applicant 0.746
approve if risk < 0.20:  54% approved, cost per applicant 0.502
approve if risk < 0.50:  85% approved, cost per applicant 0.660
approve if risk < 1.01: 100% approved, cost per applicant 1.016
emi_to_income               0.90
late_payments_2y            0.59
collateral_None             0.30
collateral_Land or house   -0.25
years_in_work              -0.18
```

## Evaluation measures

- **ROC-AUC** for ranking.
- **Cost per applicant** for the decision. We assumed that a bad loan costs four units and a refused good customer costs one. By the formula from Week 11, the best limit is then near $1/(1+4) = 0.2$.
- **Calibration:** of the loans scored 20%, about one in five should fail.
- **Error rates per group**, with the number of people in each.

## Results and interpretation

The model ranks applicants fairly well (ROC-AUC about 0.78). The limit of 0.2 costs about 0.50 units per applicant. Refusing everyone costs 0.75 and approving everyone costs 1.02. The usual limit of 0.5 costs 0.66, so the habit of using 0.5 would throw away part of the benefit.

The strongest weight is the instalment as a share of income, followed by late payments. This matches the rule that we wrote into the generator. On real data nobody can check the answer like this.

## Limitations

- The rule behind the data is simple, so real results would be less tidy.
- The split is random. A real test must train on older loans and test on newer ones.
- One split was used. See Week 8 for intervals.

## Ethical and commercial risks

- **Stand-ins for protected groups.** Province and type of work can stand in for ethnicity or caste. Test for gaps even if those columns are never used.
- **Farmers and migrant families** may have irregular income that looks risky on paper and is not.
- **Self-fulfilling refusals.** A group that is always refused never gets the chance to show that it repays.
- **Commercial:** one wrong limit is applied to thousands of loans at once. A good year in the training data hides the losses of a bad one.

## Possible deployment

Use the score as advice for a loan officer. Show the three main reasons with each score. Let applicants ask for a human review. Follow the default rate, approval rate and gaps per group every month, and set in advance the level at which the model is switched off.

## Questions to extend it

1. Add a third decision, "ask for more documents". Which risk range should get it?
2. How much does the result change without `province`?
3. How would you test the model on people who were refused in the past?
