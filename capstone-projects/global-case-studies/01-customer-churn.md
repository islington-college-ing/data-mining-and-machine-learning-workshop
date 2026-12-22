# Case study: customer churn at a telecom company

> **Fictional sample data.** IBM published this dataset to demonstrate its software. The company does not exist. It is not real market data.

**Task:** binary classification · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

A telecom company loses customers every month. This is called **churn**. It wants to make an offer to the customers who are about to leave, and not to everybody else.

## Why it matters

Winning a new customer usually costs more than keeping one. But offers cost money too, and an offer to someone who was happy is a gift for nothing.

## Available data

`load("telco_churn")`: 7,043 customers with 19 usable features. The licence of the IBM repository is Apache 2.0. The file downloads on first use. Eleven values of `TotalCharges` are blank. They belong to customers in their first month, so filling them with 0 is correct here. Check the reason before you fill a gap.

## Features and target

- **Target:** `Churn`.
- **Features:** months with the company, contract, monthly bill, services and way of paying.
- **Leave out `customerID`.** It is only a name tag.
- **Watch the timing.** The table is a snapshot. In a real project, take the features at one date and look for churn in the three months **after** it.

## Suitable algorithms and why

- **Logistic regression:** quick, gives usable probabilities, and explains itself.
- **Gradient boosting** (or XGBoost): often the strongest on tables of mixed columns.
- **A neural network** gains little on 7,000 rows of this kind. Test it, but do not expect much.

## Implementation

Full versions: [Week 5, boosting and XGBoost](../../week-05/notebooks/03_boosting_and_xgboost.ipynb) and [Week 3, logistic regression](../../week-03/notebooks/03_logistic_regression.ipynb). [Week 11, notebook 4](../../week-11/notebooks/04_transfer_learning_and_automl.ipynb) lets a small AutoML search loose on the same table.

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dmml.datasets import load

churn = load("telco_churn")
y = (churn["Churn"] == "Yes").astype(int)
X = pd.get_dummies(churn.drop(columns=["customerID", "Churn"]).fillna({"TotalCharges": 0}), dtype=float)  # blank = first month
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
bill = X_test["MonthlyCharges"].to_numpy()
print(f"{y_test.mean():.1%} of {len(y_test):,} test customers left")
# Assumed: an offer costs $20, works for 25% of customers who would leave, and saves 6 months of bills
for name, m in {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "boosting": GradientBoostingClassifier(random_state=42),
}.items():
    p = m.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    offer = p * 0.25 * 6 * bill > 20
    profit = (0.25 * 6 * bill[offer] * y_test.to_numpy()[offer]).sum() - 20 * offer.sum()
    print(f"{name}: ROC-AUC {roc_auc_score(y_test, p):.3f}, average precision {average_precision_score(y_test, p):.3f}, "
          f"offers to {offer.mean():.0%}, assumed profit ${profit:,.0f}")
everyone = (0.25 * 6 * bill * y_test.to_numpy()).sum() - 20 * len(y_test)
print(f"offer to everyone: assumed profit ${everyone:,.0f}")
```

**Output when we ran it:**

```text
26.5% of 1,761 test customers left
logistic: ROC-AUC 0.846, average precision 0.636, offers to 46%, assumed profit $29,317
boosting: ROC-AUC 0.846, average precision 0.654, offers to 44%, assumed profit $29,378
offer to everyone: assumed profit $16,253
```

## Evaluation measures

- **Average precision** and ROC-AUC for ranking.
- **Profit of the campaign**, with the assumptions written down. We assumed that an offer costs 20 dollars, that it keeps one in four of those who would have left, and that a kept customer pays for six more months.
- For the campaign itself: a **control group** that gets no offer.

## Results and interpretation

The two models have the same ROC-AUC (about 0.846) and almost the same assumed profit. The simple model is enough here.

Sending the offer to everybody would earn about 16,000 dollars under our assumptions. Choosing with a model earns about 29,000. Notice that the best plan sends offers to nearly **half** of the customers, not to a small top list. That follows from the assumptions: the offer is cheap and the bills are high. Change them and the plan changes. Try a success rate of 10%.

## Limitations

- The data is fictional and clean.
- The model predicts who leaves. It does **not** predict who can be persuaded. Some would leave anyway, and some leave **because** the call reminds them that they can. Estimating the effect of the offer itself is called uplift modelling.
- The profit figure has no interval. It comes from one split.

## Ethical and commercial risks

- **Loyalty is punished.** Only customers who look ready to leave get a good price. When the others find out, they feel cheated.
- **Age and money.** The table holds `gender` and `SeniorCitizen`. Check who gets the offers.
- **Commercial:** customers learn that a complaint brings a discount. The model may then create the behaviour that it predicts.

## Possible deployment

Score all customers monthly. Send the list to the retention team with the two or three main reasons. Keep 10% of the list without an offer to measure the real effect. Watch for drift after every price change, by you or by a competitor.

## Questions to extend it

1. For which success rate of the offer does the campaign stop making money?
2. Cluster the customers first, then build one model per group. Is it better than one model for all?
3. Does the model work as well for customers in their first three months?
