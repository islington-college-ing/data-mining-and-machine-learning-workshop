# Case study: credit card fraud (European card data)

> **Real data, not run here.** The dataset must be downloaded from Kaggle with a free account, so this repository neither includes it nor reports results for it. The runnable stand-in is our **synthetic** wallet data.

**Task:** rare-event classification · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

A card company wants to stop stolen cards while a payment is still being processed. About one payment in 600 in this dataset is fraudulent.

## Why it matters

The customer, the shop and the bank all lose from fraud, and all suffer when a good card is refused. It is also one of the oldest and most successful uses of machine learning in business.

## Available data

The *Credit Card Fraud Detection* dataset comes from the Machine Learning Group of the Université Libre de Bruxelles (ULB).

| Fact | Value |
|---|---|
| Payments | 284,807 by European cardholders, over two days in September 2013 |
| Frauds | 492, which is 0.172% |
| Columns | `Time`, `Amount`, `Class`, and `V1` to `V28` |
| Licence | Listed as the Open Data Commons Database Contents License (DbCL) 1.0. Check the Kaggle page before use. |

`V1` to `V28` are principal components (Week 9). The owners hid the original columns to protect customers. This is good for privacy and bad for explanation: a reason such as "V14 is low" means nothing to anybody.

**How to get it**

1. Create a free account at Kaggle and accept its terms.
2. Search for "Credit Card Fraud Detection", published by `mlg-ulb`.
3. Read the licence on the page, then download the file (about 150 MB).
4. Save it as `datasets/cache/creditcard.csv`. That folder is not uploaded to GitHub.

## Features and target

- **Target:** `Class` (1 = fraud).
- **Features:** the 28 components and `Amount`. Take the logarithm of the amount.
- `Time` counts seconds from the first payment. Use it to **split** by time, and do not feed it to the model as a plain number.

## Suitable algorithms and why

- **Logistic regression** as a base. It works well on components that are already scaled.
- **Random forest or gradient boosting** for combinations. These are common choices for this kind of table.
- **Isolation Forest or an autoencoder** (a network that learns to copy normal payments) when labels are late or missing.

## Implementation

The method is the same as in [Week 11, fraud detection](../../week-11/notebooks/02_fraud_and_predictive_maintenance.ipynb), which runs. The code below has **not been run**, because it needs the Kaggle file.

```python
# NOT RUN HERE: needs datasets/cache/creditcard.csv from Kaggle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

cards = pd.read_csv("datasets/cache/creditcard.csv").sort_values("Time")
cards["log_amount"] = np.log1p(cards["Amount"])
day1, day2 = cards[cards["Time"] < 86400], cards[cards["Time"] >= 86400]  # learn from day 1, test on day 2
columns = [f"V{i}" for i in range(1, 29)] + ["log_amount"]
model = RandomForestClassifier(200, min_samples_leaf=3, n_jobs=-1, random_state=42).fit(day1[columns], day1["Class"])
score = model.predict_proba(day2[columns])[:, 1]
print("Average precision:", average_precision_score(day2["Class"], score))
print("Guessing would give:", day2["Class"].mean())
```

## Evaluation measures

- **Average precision.** With 0.17% fraud, ROC-AUC looks excellent for weak models too (Saito and Rehmsmeier, 2015).
- **Money:** each payment has its own amount, so the loss from a missed fraud is known.
- If you balance the classes by dropping normal payments, the probabilities become far too high and must be corrected (Dal Pozzolo and others, 2015).

## Results and interpretation

**We have not run this dataset, so we give no numbers.** Be careful with scores that you find online. Many tutorials balance the classes **before** they split the data. Copies of the same fraud then land in both parts, and the score is far too good. Kapoor and Narayanan (2023) found leakage of this and other kinds in papers from 17 scientific fields.

For a result that you can check, see the [wallet fraud case](../nepal-case-studies/06-wallet-fraud.md), which runs on synthetic data.

## Limitations

- There are only two days, so there is no season and no slow change.
- The data is from 2013. Card fraud has changed a great deal since then.
- Hidden columns make it impossible to build features from a customer's history.

## Ethical and commercial risks

- A wrongly blocked card can leave a traveller without money.
- A bank must be able to explain a refusal, and with hidden columns it cannot.
- **Commercial:** a model from a public contest is not a product. Response time, late labels and criminals who adapt are the real difficulties.

## Possible deployment

A fast model scores every payment in milliseconds. A slower and richer model looks at the doubtful ones. People check the rest. Labels from complaints come back weeks later, so retraining must wait for them or correct for the delay.

## Questions to extend it

1. Download the data and compare a random split with the split by time. Which score is higher, and which is more honest?
2. Leave out 90% of the normal payments in training. What happens to the ranking, and what happens to the probabilities?
3. Which three features would you build if the columns were not hidden?

**Sources.** Dal Pozzolo, A., Caelen, O., Johnson, R. A. and Bontempi, G. (2015) 'Calibrating probability with undersampling for unbalanced classification', *IEEE Symposium Series on Computational Intelligence*, pp. 159-166. Kapoor, S. and Narayanan, A. (2023) 'Leakage and the reproducibility crisis in machine-learning-based science', *Patterns*, 4(9), 100804. Saito, T. and Rehmsmeier, M. (2015) 'The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets', *PLoS ONE*, 10(3), e0118432.
