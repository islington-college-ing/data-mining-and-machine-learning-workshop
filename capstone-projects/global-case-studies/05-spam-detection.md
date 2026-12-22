# Case study: SMS spam detection

> **The spam dataset described here was not run.** The runnable stand-in uses **real film-review sentences**. It shows the same pipeline on a different question, so its numbers say nothing about spam.

**Task:** text classification · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

Phones receive messages about fake prizes, loans and bank blocks. A filter should move them away without ever hiding a real message.

## Why it matters

One click on a false link can empty an account. But a hidden message from a hospital or an employer may be just as harmful.

## Available data

**SMS Spam Collection** (UCI Machine Learning Repository, CC BY 4.0; Almeida, Gómez Hidalgo and Yamakami, 2011). It holds 5,574 English messages: 4,827 normal and 747 spam (13.4%). The messages came mostly from the United Kingdom and Singapore. It is one text file and downloads from UCI without an account.

**Stand-in that runs here:** `load("movie_sentences")`, 10,662 real sentences marked positive or negative.

**How to switch to spam:** save the UCI file as `datasets/cache/SMSSpamCollection`. Then replace the two loading lines by the following, which has **not been run** here:

```python
# NOT RUN HERE: needs the file from UCI
import pandas as pd

df = pd.read_csv("datasets/cache/SMSSpamCollection", sep="\t", names=["label", "text"], quoting=3).drop_duplicates("text")
df["positive"] = (df["label"] == "spam").astype(int)
```

Removing duplicates is important. Spam is sent many times. If copies land in both training and test, the score is too good.

## Features and target

- **Target:** spam or not.
- **Features:** counts of words, or TF-IDF weights. For spam, pieces of words also help, because senders write "fr33" and "w1n".
- Useful extra features: number of digits, a link, length, and whether the sender is in the contacts.

## Suitable algorithms and why

- **Naive Bayes:** the classic filter. Fast, small and able to learn from few messages.
- **Logistic regression on TF-IDF:** as fast, usually better probabilities, and readable weights.
- **Large language models:** stronger with new wording, but slower and more costly, and the message may have to leave the phone.

## Implementation

Related notebooks: [Week 11, recommendation and sentiment](../../week-11/notebooks/03_recommendation_and_sentiment.ipynb) and [Week 10, RNNs](../../week-10/notebooks/03_rnn_sequences.ipynb).

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from dmml.datasets import load

# STAND-IN: film-review sentences (positive or negative), not spam. The pipeline is the same.
df = load("movie_sentences").drop_duplicates("text")
text_train, text_test, y_train, y_test = train_test_split(df["text"], df["positive"], test_size=0.2, stratify=df["positive"], random_state=42)
models = {
    "naive Bayes on word counts": make_pipeline(CountVectorizer(min_df=2), MultinomialNB()),
    "logistic regression on TF-IDF": make_pipeline(TfidfVectorizer(min_df=2, sublinear_tf=True), LogisticRegression(max_iter=1000)),
    "logistic regression on letters": make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True), LogisticRegression(max_iter=1000)),
}
for name, m in models.items():
    p = m.fit(text_train, y_train).predict_proba(text_test)[:, 1]
    honest = np.sort(p[y_test == 0])
    strict = honest[int(0.99 * len(honest))]  # only 1% of class 0 may be flagged
    print(f"{name:31} accuracy {accuracy_score(y_test, p > 0.5):.3f}, average precision {average_precision_score(y_test, p):.3f}, "
          f"recall at 1% false alarms {(p[y_test == 1] > strict).mean():.2f}")
```

**Output when we ran it:**

```text
naive Bayes on word counts      accuracy 0.774, average precision 0.848, recall at 1% false alarms 0.20
logistic regression on TF-IDF   accuracy 0.774, average precision 0.857, recall at 1% false alarms 0.24
logistic regression on letters  accuracy 0.771, average precision 0.856, recall at 1% false alarms 0.23
```

## Evaluation measures

- **Recall at 1% false alarms.** Fix the harm to normal messages first, then see how much spam is caught.
- **Average precision** for comparing models.
- Accuracy alone is weak. With 13.4% spam, a filter that does nothing is 86.6% accurate.

## Results and interpretation

**These results are for film sentences, not for spam.** The three pipelines are about equal, with an accuracy of about 77%. With the strict rule of 1% false alarms, each one finds only 20% to 24% of the positive sentences. This shows how much a strict rule costs, and why "77% accurate" does not tell you whether a filter is ready to use.

We expect spam to be easier than film opinions, because spam uses special words and numbers. That is an expectation and not a result. Run it and see.

## Limitations

- The collection is from 2011 or earlier. The tricks have changed.
- It is in English. Messages in Nepali, or Nepali written with Latin letters, need new data.
- Spammers react to filters. No test on old messages can show that.

## Ethical and commercial risks

- **Privacy.** Reading private messages is serious. Do the work on the phone if possible, and collect examples only with consent.
- **Silent harm.** Users do not know which messages were hidden. Keep them in a visible folder.
- **Unequal errors.** People who write in dialect or mix languages may be filtered more often. Test it.
- **Commercial:** blocking the honest messages of a bank or a shop can lead to complaints and claims.

## Possible deployment

Three levels: normal, "looks suspicious" with a warning, and spam folder. Let users correct mistakes with one tap. Retrain often. Keep a fixed test set of important real messages, such as one-time codes and appointment reminders, that must **never** be blocked.

## Questions to extend it

1. Run the UCI data. Which model is best at 1% false alarms?
2. Write "w1n" and "fr33" in ten spam messages. Which of the three pipelines survives?
3. How would you collect 500 labelled Nepali messages in a legal and fair way?

**Source.** Almeida, T. A., Gómez Hidalgo, J. M. and Yamakami, A. (2011) 'Contributions to the study of SMS spam filtering: new collection and results', *Proceedings of the 11th ACM Symposium on Document Engineering*, pp. 259-262.
