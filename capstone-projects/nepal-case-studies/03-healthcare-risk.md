# Case study: healthcare risk prediction

> **This is real data, but it is not Nepali data.** The case uses the Breast Cancer Wisconsin (Diagnostic) dataset from the United States, which comes with scikit-learn. No public patient data from Nepal was used. The result says nothing about patients or hospitals in Nepal.

**Task:** binary classification · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

A small sample of cells is taken from a breast lump and photographed under a microscope. Is the lump cancer? A model could help a busy laboratory decide which samples a specialist must look at first.

## Why it matters

A missed cancer can cost a life. A false alarm causes fear, travel and extra tests. For a patient who lives a day's journey from a hospital, an unnecessary call-back is not a small thing.

## Available data

`load_breast_cancer()`: 569 real samples, 212 malignant and 357 benign. There are 30 numbers for each sample, all measured from the picture of the cell nuclei. The dataset was created by Wolberg, Mangasarian and Street (1993), from the UCI Machine Learning Repository, with a CC BY 4.0 licence.

It has no age, hospital or other facts about the patient. So we **cannot** check whether the model works equally well for different groups.

## Features and target

- **Target:** malignant or benign. **Trap:** scikit-learn codes malignant as **0**. We turn it round, so that 1 means cancer.
- **Features:** size, shape and texture of the nuclei, such as `mean radius` and `worst concave points`.

## Suitable algorithms and why

- **Logistic regression with scaling:** strong when the classes are nearly separable by a straight line, and simple enough for a doctor to question.
- **Random forest:** a check on whether more complex patterns help.
- A deep network is not suitable. There are only 569 rows.

## Implementation

Related notebooks: [Week 8, metrics and thresholds](../../week-08/notebooks/01_metrics_and_thresholds.ipynb) and exercise B5 in the [Week 11 solutions](../../week-11/solutions/solutions.ipynb).

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dmml.evaluate import confusion_counts

data = load_breast_cancer()
X, y = data.data, (data.target == 0).astype(int)  # the file codes malignant as 0, so turn it round
folds = StratifiedKFold(10, shuffle=True, random_state=42)
models = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "forest": RandomForestClassifier(300, random_state=42),
}
print(f"{len(y)} patients, {y.sum()} with cancer")
for name, m in models.items():
    p = cross_val_predict(m, X, y, cv=folds, method="predict_proba")[:, 1]
    print(f"{name}: ROC-AUC {roc_auc_score(y, p):.3f}")
    for t in (0.5, 0.2, 0.05):
        c = confusion_counts(y, p >= t)
        print(f"  threshold {t:.2f}: missed cancers {c['FN']:2}, healthy people called back {c['FP']:3}")
```

**Output when we ran it:**

```text
569 patients, 212 with cancer
logistic: ROC-AUC 0.995
  threshold 0.50: missed cancers 10, healthy people called back   4
  threshold 0.20: missed cancers  6, healthy people called back  17
  threshold 0.05: missed cancers  1, healthy people called back  52
forest: ROC-AUC 0.989
  threshold 0.50: missed cancers 14, healthy people called back  11
  threshold 0.20: missed cancers  3, healthy people called back  36
  threshold 0.05: missed cancers  3, healthy people called back  91
```

## Evaluation measures

- **Recall** (sensitivity): the share of cancers found. This comes first.
- **False call-backs**, as a count, because staff and patients feel the count.
- **Calibration**, if a doctor will read the number as a probability.
- Accuracy hides the difference between the two mistakes, so it should not lead.

## Results and interpretation

Both models rank almost perfectly, and the simple one is at least as good as the forest. The threshold is what matters for patients. At 0.5 the logistic regression misses 10 of 212 cancers. At 0.05 it misses 1, and 52 healthy people are called back. Which is better? The model cannot say. A hospital must decide with doctors and patients.

Be careful with this success. These samples were already chosen for testing, and the measurements were made with care. A model for early screening of the general public faces a far harder problem.

## Limitations

- The data is about thirty years old and from one centre.
- 37% of the samples are cancer. In screening the share is far lower, so precision would fall sharply.
- No outside test. A medical model must be tested on patients from another hospital.

## Ethical and commercial risks

- **Wrong target.** Obermeyer and others (2019) studied a widely used health algorithm that predicted **cost** and used it as a sign of need. Black patients at the same score were sicker, because less money had been spent on them. Always ask what the label really measures.
- **Privacy.** Health information is sensitive under Nepal's Individual Privacy Act, 2018 (2075). Get legal advice before you collect or share any.
- **Over-trust.** Tired staff may stop looking for themselves.
- **Commercial:** a missed diagnosis can lead to legal claims and to loss of trust in the whole hospital.

## Possible deployment

Use it to **sort the queue**, never to send anyone home. A specialist reads every sample, and the model only changes the order. Record disagreements between the doctor and the model and study them each month. Medical software also needs approval from the responsible authority.

## Questions to extend it

1. Suppose only 1% of the samples were cancer. Calculate the precision at each threshold.
2. Which five features are enough to keep recall at the same level?
3. What data would you need, and whose permission, to repeat this study in a hospital in Nepal?

**Source.** Obermeyer, Z., Powers, B., Vogeli, C. and Mullainathan, S. (2019) 'Dissecting racial bias in an algorithm used to manage the health of populations', *Science*, 366(6464), pp. 447-453.
