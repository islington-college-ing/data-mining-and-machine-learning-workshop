# Case study: predictive maintenance

> **The AI4I dataset described here was not run.** It is itself synthetic: its authors made it to imitate a real factory. The runnable stand-in is our own **synthetic** turbine data.

**Task:** rare-event classification · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

Machines wear out. A company can repair them when they break (expensive), or on a fixed calendar (often too early). A third way is to repair them when the data shows that a failure is near.

## Why it matters

An unplanned stop can halt a whole factory or leave a town without power. Too many inspections waste skilled people and good parts.

## Available data

**AI4I 2020 Predictive Maintenance Dataset** (UCI Machine Learning Repository, CC BY 4.0, introduced by Matzka, 2020). It has 10,000 rows with air and process temperature, turning speed, torque, tool wear and product quality. A row can have one of five failure types: tool wear, heat, power, overload or random. It downloads as one CSV file from the UCI website, with no account.

**Trap:** the file has one column for each failure type besides the general one, `Machine failure`. If you leave these five columns among the features, the model reads the answer. The score is then close to perfect and worthless.

**Stand-in that runs here:** `load("hydropower_sensors")`, 6,000 synthetic turbine readings with silt, vibration, temperature, oil pressure and load.

## Features and target

- **Target:** `failure_within_7d`. The word **within** is important. You want a warning early enough to act.
- **Features:** sensor values, hours since the last service, and combinations of them.
- With real sensor streams, trends are often better than single values, for example the rise in vibration over 24 hours.

## Suitable algorithms and why

- **Hours since service:** the maintenance calendar, as a rule. This is the rival.
- **Logistic regression** and **gradient boosting** when there are enough recorded failures.
- **Isolation Forest** when there are almost none, as with a new machine.
- **Survival analysis** when you want the remaining lifetime and not a yes or no.

## Implementation

Full version: [Week 11, fraud detection and predictive maintenance](../../week-11/notebooks/02_fraud_and_predictive_maintenance.ipynb). [Week 6, DBSCAN](../../week-06/notebooks/02_hierarchical_and_dbscan.ipynb) looks for unusual readings in the same data.

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dmml.datasets import load

turbines = load("hydropower_sensors")  # synthetic stand-in
X, y = turbines.drop(columns="failure_within_7d"), turbines["failure_within_7d"]
folds = StratifiedKFold(5, shuffle=True, random_state=42)
scores = {
    "logistic": cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()), X, y, cv=folds, method="predict_proba")[:, 1],
    "boosting": cross_val_predict(GradientBoostingClassifier(n_estimators=80, learning_rate=0.05, subsample=0.7, random_state=42), X, y,
                                  cv=folds, method="predict_proba")[:, 1],
    "isolation forest (no labels)": -IsolationForest(n_estimators=200, random_state=42).fit(X).score_samples(X),
    "hours since service": X["hours_since_service"].to_numpy(),
}
print(f"{len(y):,} readings, {y.mean():.1%} followed by failure (the average precision of guessing)")
for name, s in scores.items():
    worst = np.argsort(-s)[: len(s) // 10]  # inspect the 10% with the highest score
    print(f"{name:29} average precision {average_precision_score(y, s):.3f}, ROC-AUC {roc_auc_score(y, s):.3f}, "
          f"failures found in the top 10%: {y.to_numpy()[worst].sum() / y.sum():.0%}")
```

**Output when we ran it:**

```text
6,000 readings, 3.0% followed by failure (the average precision of guessing)
logistic                      average precision 0.305, ROC-AUC 0.866, failures found in the top 10%: 67%
boosting                      average precision 0.320, ROC-AUC 0.861, failures found in the top 10%: 68%
isolation forest (no labels)  average precision 0.182, ROC-AUC 0.764, failures found in the top 10%: 45%
hours since service           average precision 0.097, ROC-AUC 0.776, failures found in the top 10%: 30%
```

## Evaluation measures

- **Average precision**, because failures are rare.
- **Failures found when the team can inspect only 10%** of the readings.
- **Cost**, from the price of an inspection, a planned repair and an unplanned stop.
- **Warning time:** how many days before the failure did the alarm come?

## Results and interpretation

If the team inspects the 10% with the highest score, the supervised models find about two thirds of the failures. The calendar rule finds 30%. The Isolation Forest, which never saw a failure label, finds 45%. That makes it a good start while labels are being collected.

Logistic regression and boosting are about equal. Precision is low for all of them: most inspected turbines are fine. The cost calculation in the notebook shows why this can still save money.

## Limitations

- Our readings are independent rows. Real readings from one turbine are similar from hour to hour, so a random split would put near-copies in both parts. Split by **machine** or by **time**.
- Good maintenance removes the failures that you want to learn from.
- Sensors fail too. A broken sensor often looks like a broken machine.

## Ethical and commercial risks

- **Safety.** A quiet model is not proof of a safe machine. Never drop legally required inspections because of a score.
- **Jobs and blame.** Technicians may feel watched, and they hold the knowledge that you need. Include them from the start.
- **Commercial:** too many false alarms, and people switch the system off. Then you have paid for nothing.

## Possible deployment

Run the model near the machine, because the connection to a mountain site can fail. Show the technician the reason and let them answer "real" or "false". Those answers are your next training data. Begin with a trial year in which the old calendar stays in force.

## Questions to extend it

1. Download AI4I 2020 and train once **with** and once **without** the five failure-type columns. Compare the scores.
2. In our data, which reading changes first before a failure? Why can this table not answer that?
3. An inspection costs Rs 40,000 and a stop Rs 15 lakh (both assumed). Should all readings above 2% risk be inspected?

**Source.** Matzka, S. (2020) 'Explainable artificial intelligence for predictive maintenance applications', *Third International Conference on Artificial Intelligence for Industries (AI4I)*, pp. 69-74.
