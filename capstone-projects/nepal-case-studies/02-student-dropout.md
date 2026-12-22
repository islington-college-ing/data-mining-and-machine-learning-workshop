# Case study: early warning for student drop-out

> **Synthetic data.** The students were invented by a program for teaching. Nothing here describes real students or colleges in Nepal.

**Task:** binary classification and ranking · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

A college has a few tutors and many students. It wants to know early in the semester who may leave, so that a tutor can call them.

## Why it matters

Leaving costs a student time, money and confidence. A phone call at the right moment can help. A call three months later cannot. The real question is not "who will leave?" but "whom can we still help, with the calls we can afford?"

## Available data

`load("nepal_students")`: 1,200 synthetic students with nine columns besides the target. Study hours and travel time have gaps. A real college would have attendance and marks. It would need **consent and a clear purpose** before it used money or health information.

## Features and target

- **Target:** `dropped_out`.
- **Features:** school grade, attendance, study hours, travel time, job, internet at home, faculty and internal marks.
- **Leave out `final_score`.** It is known at the end, when it is too late to help. Using it would be leakage.

## Suitable algorithms and why

- **A simple rule**, "call the students with the lowest attendance", is the rival to beat. It costs nothing and everyone understands it.
- **Logistic regression** combines several weak signs, and a tutor can read the reasons.
- **Random forest** can find combinations, such as a long journey together with a job.

## Implementation

Related notebooks: [Week 1, first models](../../week-01/notebooks/02_first_models.ipynb) for the same data, and [Week 8, metrics and thresholds](../../week-08/notebooks/01_metrics_and_thresholds.ipynb) for choosing a cut-off.

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dmml.datasets import load

students = load("nepal_students")
y = students["dropped_out"]
X = pd.get_dummies(students.drop(columns=["dropped_out", "final_score"]), dtype=float)  # final_score is known too late
folds = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    "logistic": make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression()),
    "forest": make_pipeline(SimpleImputer(), RandomForestClassifier(300, min_samples_leaf=5, random_state=42)),
}
print(f"{y.mean():.0%} dropped out. The tutors can call 120 of {len(y)} students.")
scores = {name: cross_val_predict(m, X, y, cv=folds, method="predict_proba")[:, 1] for name, m in models.items()}
scores["rule: lowest attendance"] = -students["attendance_pct"].to_numpy()
for name, s in scores.items():
    called = np.argsort(-s)[:120]
    hits = y.to_numpy()[called].sum()
    print(f"{name:24} ROC-AUC {roc_auc_score(y, s):.3f}, precision@120 {hits / 120:.2f}, recall {hits / y.sum():.2f}")
```

**Output when we ran it:**

```text
29% dropped out. The tutors can call 120 of 1200 students.
logistic                 ROC-AUC 0.779, precision@120 0.78, recall 0.27
forest                   ROC-AUC 0.763, precision@120 0.72, recall 0.25
rule: lowest attendance  ROC-AUC 0.746, precision@120 0.68, recall 0.24
```

## Evaluation measures

The tutors can make 120 calls. So the natural measures are **precision@120** (how many of the 120 really were at risk) and **recall** (what share of all future leavers were on the list). Accuracy is not useful here, because it does not know about the 120 calls.

## Results and interpretation

If the tutors picked 120 students at random, about 29% would be leavers. The attendance rule reaches 68%, and the logistic regression 78%. The forest is between them.

So the model beats a very good simple rule by about ten percentage points, or roughly 12 more useful calls in 120. Whether this is worth a software project is a fair question. Recall is low for everybody, about a quarter. That is not the fault of the model. There are about 350 leavers and only 120 calls.

## Limitations

- The model finds students who **look like** earlier leavers. It does not know who would be helped by a call. That needs an experiment.
- When tutors start to help, the labels change: a student who was at risk and stayed counts as "no risk". Retraining on such data slowly spoils the model.
- One year of students is not the next year of students.

## Ethical and commercial risks

- **Labels can harm.** A teacher who sees "high risk" may expect less from the student. Show the list only to people who will help.
- **Unequal errors.** Students who work or live far away may be flagged too often. This can feel like punishment for being poor.
- **Privacy.** Students should know that the system exists and be able to ask what it says about them.
- **Commercial:** a list that nobody follows up costs money and trust and helps nobody.

## Possible deployment

Score all students in week 4 and again in week 8. Send each tutor a short list with reasons, such as "attendance fell to 52%". Record who was called and what happened. In the first year, leave a small random group on the normal process, so that the college can measure whether the calls work.

## Questions to extend it

1. Can you predict at week 4 with attendance alone?
2. Compare recall for students with and without a part-time job. Is it fair?
3. The college can hire one more tutor and make 60 more calls. How many more leavers would be reached?
