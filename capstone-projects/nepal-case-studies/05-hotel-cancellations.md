# Case study: hotel booking cancellations

> **Synthetic data.** The bookings were invented by a program for teaching. Nothing here describes real hotels or tourists in Nepal.

**Task:** binary classification, used as a probability · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

A guest books a room and later cancels. The hotel wants to know how many of the bookings for a date will really arrive, and which guests to contact.

## Why it matters

An empty room on a festival night cannot be sold again. Accepting more bookings than there are rooms (**overbooking**) fills the gaps, but if the guess is wrong, a tired family arrives and has no bed.

## Available data

`load("hotel_bookings")`: 3,000 synthetic bookings in five tourist towns. Real hotels have this data in their booking system. Two warnings apply. Agencies sometimes cancel and rebook the same guest, and "no-shows" may be recorded in another table.

## Features and target

- **Target:** `cancelled`.
- **Features:** days between booking and arrival, month, deposit, channel, type of guest, price, and whether the guest came or cancelled before.
- We replace the month number by one yes-or-no column for the monsoon. Month 12 is next to month 1 in real life, and a straight-line model does not know that.
- **Leave out** changes made shortly before the cancellation. They are part of the event you want to predict.

## Suitable algorithms and why

- **Logistic regression:** good probabilities, and reasons a manager can read.
- **Gradient boosting:** finds combinations, such as a long wait together with no deposit.
- A hard yes-or-no answer is less useful here. The hotel adds up **probabilities** to get the expected number of empty rooms.

## Implementation

Full versions: [Week 2, the CRISP-DM walkthrough](../../week-02/notebooks/01_crisp_dm_walkthrough.ipynb) and [Week 5, decision trees](../../week-05/notebooks/01_decision_trees.ipynb). [Week 11, notebook 4](../../week-11/notebooks/04_transfer_learning_and_automl.ipynb) shows what happens to this model when the refund rule changes.

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dmml.datasets import load

hotel = load("hotel_bookings")
hotel["monsoon"] = hotel["month"].isin([6, 7, 8]).astype(int)
X, y = pd.get_dummies(hotel.drop(columns=["cancelled", "month"]), dtype=float), hotel["cancelled"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
print(f"cancelled: {y_test.mean():.3f}. Brier score if everyone gets the average risk: {y_test.mean() * (1 - y_test.mean()):.3f}")
for name, m in {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression()),
    "boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, random_state=42),
}.items():
    p = m.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    print(f"{name:9} ROC-AUC {roc_auc_score(y_test, p):.3f}, Brier score {brier_score_loss(y_test, p):.3f}")
    # Expected number of empty rooms in random groups of 40 bookings
    groups = np.random.default_rng(42).permutation(len(p))[:720].reshape(-1, 40)
    error = np.abs(p[groups].sum(axis=1) - y_test.to_numpy()[groups].sum(axis=1)).mean()
    print(f"          average error for 40 bookings: {error:.1f} cancellations")
```

**Output when we ran it:**

```text
cancelled: 0.311. Brier score if everyone gets the average risk: 0.214
logistic  ROC-AUC 0.759, Brier score 0.174
          average error for 40 bookings: 2.1 cancellations
boosting  ROC-AUC 0.762, Brier score 0.176
          average error for 40 bookings: 2.2 cancellations
```

## Evaluation measures

- **ROC-AUC** for deciding whom to call first.
- **Brier score:** the average squared difference between the predicted chance and what happened. Lower is better. It punishes probabilities that are too sure.
- **Error in the number of cancellations** for a group of 40 bookings. This is the number the manager really uses.

## Results and interpretation

Both models are about equal (ROC-AUC about 0.76). The Brier score falls from 0.214, which is what you get by giving everyone the average risk, to about 0.175.

Single guests are hard to predict, but **groups are easier**. For 40 bookings with about 12 cancellations, the forecast is wrong by about 2 on average. One booking is like one coin toss, and errors cancel when you add many. A hotel should therefore use the model for planning, not for judging one guest.

## Limitations

- We made groups at random. Real bookings for one night are linked: one storm or one strike cancels many at once, and the error is then far larger.
- The data has no year, so changes over time cannot be seen.
- Prices and deposits were set by the hotel. The model cannot say what a **new** deposit rule would do.

## Ethical and commercial risks

- **Unequal treatment.** A higher deposit for guests from one country, because "the model says so", is discrimination with a computer in between. Compare the flags by type of guest.
- **Overbooking harms people.** Decide first who is moved, where they sleep and who pays.
- **Commercial:** one public complaint about a lost room can cost more than many empty ones.

## Possible deployment

Each morning, add up the risks for every date in the next 60 days and show the expected arrivals with a range. Send a friendly confirmation message to the bookings with the highest risk. Start without any overbooking, and compare forecast and fact for one season.

## Questions to extend it

1. An empty room costs Rs 4,000 and a guest without a room costs Rs 15,000 (both assumed). How many extra bookings should a hotel with 40 rooms accept?
2. Does the model work as well for the monsoon as for October?
3. How would you test whether the confirmation message reduces cancellations?
