# Case study: network intrusion detection

> **The UNSW-NB15 dataset described here was not run.** The small demonstration uses **synthetic** traffic invented in the code below. Its numbers show an idea and not the performance of any real system.

**Task:** anomaly detection and rare-event classification · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

A company's network carries thousands of connections a second. A few come from attackers who look for open doors or carry data out. A security team must find them in time.

## Why it matters

A break-in can stop a hospital or publish the data of every customer. But a tired team that gets a thousand false alarms a day stops reading them.

## Available data

**UNSW-NB15** (Moustafa and Slay, 2015), from the University of New South Wales in Canberra. It has about 2.54 million records with 49 features, normal traffic and nine kinds of attack. Ready-made parts have 175,341 training and 82,332 test records.

- **How it was made:** a traffic generator in a laboratory mixed normal activity with artificial attacks. It is not a recording of a real company.
- **Terms:** the university allows free use for academic research. Commercial use must be agreed with the authors, and they ask you to cite their papers. Read the terms on the university's page before you download.

Older datasets such as KDD Cup 1999 are still used in tutorials. Avoid them for new work, because their traffic and attacks are from the 1990s.

## Features and target

- **Target:** attack or normal. The kind of attack is a second, multiclass target.
- **Features:** bytes, packets, duration, protocol, and counts over the last connections.
- **Leave out IP addresses.** In a laboratory the attacks come from a few machines, and the model would only learn their numbers.

## Suitable algorithms and why

| Method | Good at | Bad at |
|---|---|---|
| Signature rules | Known attacks, very few false alarms | Anything new |
| Supervised model (forest, boosting) | Known kinds of attack, and variations of them | Kinds that are missing in training |
| Anomaly detection (Isolation Forest) | Can notice something new | Many false alarms: unusual is not the same as bad |

A real system combines all three.

## Implementation

Related notebooks: [Week 11, fraud detection](../../week-11/notebooks/02_fraud_and_predictive_maintenance.ipynb) for Isolation Forest against supervised models, and [Week 6, DBSCAN](../../week-06/notebooks/02_hierarchical_and_dbscan.ipynb).

The demonstration asks one question: what happens when an attack is of a kind that the model has **never seen**?

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score

# SYNTHETIC traffic, invented here: log(bytes), log(packets), ports contacted, failed connections
rng = np.random.default_rng(42)


def traffic(n, kind):
    normal = np.column_stack([rng.normal(8, 1.5, n), rng.normal(3, 1, n), rng.poisson(2, n), rng.poisson(0.3, n)])
    if kind == "scan":  # touches many ports, most connections fail
        normal[:, 2:] = np.column_stack([rng.poisson(40, n), rng.poisson(15, n)])
    if kind == "theft":  # one very large and otherwise quiet transfer
        normal[:, 0] = rng.normal(13.5, 0.7, n)
    return normal


X_train = np.vstack([traffic(5000, "normal"), traffic(60, "scan")])  # history holds only port scans
y_train = np.r_[np.zeros(5000), np.ones(60)]
supervised = RandomForestClassifier(200, random_state=42).fit(X_train, y_train)
anomaly = IsolationForest(n_estimators=300, random_state=42).fit(X_train[y_train == 0])
for attack in ("scan", "theft"):
    X_test, y_test = np.vstack([traffic(3000, "normal"), traffic(30, attack)]), np.r_[np.zeros(3000), np.ones(30)]
    known = "seen in training" if attack == "scan" else "NEVER seen in training"
    print(f"{attack} ({known}): average precision of supervised forest {average_precision_score(y_test, supervised.predict_proba(X_test)[:, 1]):.2f}, "
          f"isolation forest {average_precision_score(y_test, -anomaly.score_samples(X_test)):.2f}")
```

**Output when we ran it:**

```text
scan (seen in training): average precision of supervised forest 1.00, isolation forest 0.90
theft (NEVER seen in training): average precision of supervised forest 0.01, isolation forest 0.12
```

## Evaluation measures

- **Average precision**, because attacks are rare.
- **False alarms per day**, as a number of alerts. Suppose there are ten million connections a day. A false positive rate of 0.1% sounds tiny and means 10,000 alarms.
- **Recall for each kind of attack**, and separately for kinds held out of training.
- **Time to detection.**

## Results and interpretation

For the port scan, which was in the training data, the supervised forest is perfect and the Isolation Forest is good. For the data theft, which was not in the training data, the supervised model is **useless**. Its score (0.01) is what guessing would give. The Isolation Forest does better, but 0.12 is still weak. The large transfer is unusual in only one of four columns, and some honest transfers are large too.

The lesson is about design, not about these figures. A random split puts every kind of attack in both training and test, so it can never show this failure. Hold out a whole kind of attack to see it.

## Limitations

- Our traffic has four columns and very clean attacks. Real traffic is messy.
- Laboratory data has strange regularities that a model can learn by accident.
- Attackers change their behaviour as soon as a detector works.

## Ethical and commercial risks

- **Watching staff.** Network data shows who visits which site and when. Tell people, keep the data for a short time, and limit who can see it.
- **Attack on the model.** A patient attacker can slowly make bad traffic look normal, so that the next training learns it as normal.
- **Commercial:** a product that promises to "detect all unknown attacks" promises something that nobody can show. Ask the seller for the false alarms per day on **your** network.

## Possible deployment

Let the model sort alerts and not block traffic by itself. Block only on very strong and tested rules, because a wrong block can stop the business. Show the reasons with each alert, collect the analyst's decision, and retrain on recent **checked** data.

## Questions to extend it

1. Add a feature to our demonstration that would make the theft easier to see.
2. Train the supervised model on theft only and test it on scans. Is the failure the same in the other direction?
3. Download UNSW-NB15 and hold out one kind of attack completely. How much recall is lost?

**Source.** Moustafa, N. and Slay, J. (2015) 'UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)', *Military Communications and Information Systems Conference (MilCIS)*, pp. 1-6.
