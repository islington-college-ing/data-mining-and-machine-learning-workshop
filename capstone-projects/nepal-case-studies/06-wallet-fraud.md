# Case study: mobile-wallet fraud

> **Synthetic data.** The payments were invented by a program for teaching. Nothing here describes a real wallet company or real fraud rates in Nepal.

**Task:** rare-event classification · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

A wallet company handles thousands of payments an hour. A few come from criminals who have taken over an account. The company must decide in less than a second: allow, block or ask for one more check.

## Why it matters

Customers can lose their savings, and they lose trust in digital payment. But a system that blocks honest people at a shop counter also loses customers.

## Available data

`load("wallet_transactions")`: 20,000 synthetic payments, about 1.1% fraudulent. In a real company labels come from customer complaints. They arrive weeks late, and fraud that nobody noticed is labelled "honest".

## Features and target

- **Target:** `is_fraud`.
- **Features:** amount, hour, payments in the last 24 hours, age of the account, new device, new recipient, distance from the usual place, failed logins and channel.
- Most useful features compare a payment with **this customer's own habits**. They must be calculated only from earlier payments.

## Suitable algorithms and why

- **Hand-written rules** are the rival. They are fast and clear, but criminals learn them.
- **Logistic regression:** very fast, and gives probabilities that can be multiplied by the amount.
- **Forest and boosting:** often stronger on real data.
- **Isolation Forest:** needs no labels and can notice new tricks.

## Implementation

Full version: [Week 11, fraud detection and predictive maintenance](../../week-11/notebooks/02_fraud_and_predictive_maintenance.ipynb). For the measures, see [Week 8, metrics and thresholds](../../week-08/notebooks/01_metrics_and_thresholds.ipynb).

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dmml.datasets import load

wallet = load("wallet_transactions")
X, y = pd.get_dummies(wallet.drop(columns="is_fraud"), dtype=float), wallet["is_fraud"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
risk, amount, fraud = model.predict_proba(X_test)[:, 1], X_test["amount_npr"].to_numpy(), y_test.to_numpy() == 1
print(f"{fraud.sum()} frauds in {len(y_test):,} payments, average precision {average_precision_score(y_test, risk):.3f}")
REVIEW = 150  # assumed cost of one check in Rs
alerts = {
    "hand rule: over Rs 5,000 at night": (amount > 5000) & (X_test["hour"].to_numpy() < 5),
    "risk above 0.5": risk > 0.5,
    "risk x amount above Rs 150": risk * amount > REVIEW,
}
for name, a in alerts.items():
    loss = REVIEW * a.sum() + amount[fraud & ~a].sum()
    print(f"{name:34} alerts {a.sum():4}, precision {fraud[a].mean():.2f}, recall {fraud[a].sum() / fraud.sum():.2f}, loss Rs {loss:,.0f}")
print(f"{'do nothing':34} loss Rs {amount[fraud].sum():,.0f}")
```

**Output when we ran it:**

```text
87 frauds in 8,000 payments, average precision 0.771
hand rule: over Rs 5,000 at night  alerts   22, precision 0.68, recall 0.17, loss Rs 295,409
risk above 0.5                     alerts   61, precision 0.95, recall 0.67, loss Rs 71,394
risk x amount above Rs 150         alerts  146, precision 0.46, recall 0.77, loss Rs 51,153
do nothing                         loss Rs 464,802
```

## Evaluation measures

- **Average precision** (the area under the precision-recall curve). ROC-AUC looks too good when fraud is rare.
- **Money lost**, including the cost of checks. This is the measure that the company pays for.
- **Honest customers stopped per day.** Report it as a number of people.
- Never lead with accuracy. "No fraud" for everyone is about 99% accurate.

## Results and interpretation

Doing nothing loses about Rs 4.6 lakh in this test set. The night rule has fair precision and catches only 17% of the fraud. The model at 0.5 is almost always right when it alerts, but it misses a third of the cases.

The best policy multiplies risk by amount. It raises 146 alerts and more than half are wrong. It still has the lowest loss, about Rs 51,000, because a check at an assumed Rs 150 is cheap next to a stolen payment. Precision of 46% is **not** a failure here. It is a choice.

## Limitations

- Our fraud follows fixed rules. Real criminals react, so yesterday's test does not promise tomorrow's result.
- The test is random and not ordered by time.
- There are only 87 frauds in the test set, so small differences between models are noise.
- The cost of an annoyed customer is guessed.

## Ethical and commercial risks

- **Who is stopped?** New accounts, old phones and travel look risky. This describes many poor customers and migrant workers. Compare the false alarm rate between groups.
- **Privacy.** Location and payment history reveal a private life. Keep as little as possible, and for a short time.
- **No explanation.** A customer whose money is frozen needs a fast way to reach a person.
- **Commercial:** thresholds that leak help criminals. A model that fails quietly during a holiday can lose a year of savings in a day.

## Possible deployment

Score each payment as it happens. Low risk passes. Medium risk asks for one more proof. High risk is held and a person looks at it soon. Keep some simple rules as a safety net. Let a small random share of flagged payments pass after a careful check, so that the company keeps learning whether its alerts are right. Retrain often, and watch the number of alerts per hour.

## Questions to extend it

1. The team can check only 20 payments a day. Which 20?
2. At what cost per check does the model stop being worth it?
3. Train without `new_device`. How much worse does the loss become?
