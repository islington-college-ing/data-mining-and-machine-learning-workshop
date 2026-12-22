# Case study: sentiment analysis of reviews

> **Real data.** Sentence polarity dataset v1.0 (Pang and Lee, 2005), 10,662 sentences from English film reviews, distributed by NLTK with a CC BY 4.0 licence.

**Task:** text classification · **Learning Outcomes:** LO2, LO3, LO4, LO5

## The problem

A company receives more reviews than anyone can read. Managers want to know each week whether opinion is rising or falling, and which reviews need an answer.

## Why it matters

A problem with a product often shows in the words of customers before it shows in the sales. But a wrong summary can hide a real problem behind a good average.

## Available data

`load("movie_sentences")`: half positive and half negative. Three points to remember:

- The two halves are equal **by design**. Real reviews are not.
- There are no neutral sentences, so the task looks easier than it is.
- Each label comes from the critic's overall verdict on the film. Some single sentences carry the wrong label.

## Features and target

- **Target:** `positive` (1 or 0).
- **Features:** TF-IDF weights of single words and word pairs. Pairs such as "too long" help a little.
- Do **not** remove words like "not" and "no" as unimportant. They change the meaning.

## Suitable algorithms and why

- **Logistic regression on TF-IDF:** trains in seconds, runs anywhere, and each word has a visible weight.
- **RNN (Week 10):** reads the words in order, so it can in principle learn negation.
- **Pretrained language models:** usually the strongest today. They cost more, are hard to explain, and may send customer text to another company.

## Implementation

Full versions: [Week 11, recommendation and sentiment](../../week-11/notebooks/03_recommendation_and_sentiment.ipynb) and [Week 10, RNNs](../../week-10/notebooks/03_rnn_sequences.ipynb).

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from dmml.datasets import load

movies = load("movie_sentences").drop_duplicates("text")
a, b, c, d = train_test_split(movies["text"], movies["positive"], test_size=0.2, stratify=movies["positive"], random_state=42)
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(max_iter=1000)).fit(a, c)
p = model.predict_proba(b)[:, 1]
result = pd.DataFrame({"right": (p > 0.5) == d, "sure": abs(p - 0.5), "negation": b.str.contains(r"\bnot\b|n't|\bnever\b|\bno\b")})
print(f"accuracy {result['right'].mean():.3f}, baseline {max(d.mean(), 1 - d.mean()):.3f}")
print("accuracy with and without a negation word:")
print(result.groupby("negation")["right"].agg(["mean", "count"]).round(3).to_string())
for share in (1.0, 0.7, 0.5, 0.3):
    kept = result.nlargest(int(share * len(result)), "sure")
    print(f"answer only the surest {share:4.0%}: accuracy {kept['right'].mean():.3f}")
words = pd.Series(model[1].coef_[0], model[0].get_feature_names_out()).sort_values()
print("most negative:", ", ".join(words.index[:6]), "| most positive:", ", ".join(words.index[-6:]))
```

**Output when we ran it:**

```text
accuracy 0.782, baseline 0.500
accuracy with and without a negation word:
           mean  count
negation              
False     0.802   1702
True      0.705    431
answer only the surest 100%: accuracy 0.782
answer only the surest  70%: accuracy 0.854
answer only the surest  50%: accuracy 0.897
answer only the surest  30%: accuracy 0.941
most negative: too, bad, dull, boring, only, no | most positive: entertaining, enjoyable, solid, still, funny, and
```

## Evaluation measures

- **Accuracy**, because the classes are equal here. With real, unequal reviews use precision and recall for the negative class.
- **Accuracy on difficult groups**, such as sentences with a negation.
- **Accuracy at a given coverage:** how good is the model if it may say "I am not sure"?

## Results and interpretation

The model is right for 78% of the sentences, where guessing gives 50%. Behind the average there are two useful facts.

**Negation hurts.** Sentences with "not", "no", "never" or "n't" reach about 71%. The others reach 80%. The model adds up words and does not follow grammar.

**The model knows when it is unsure.** If it answers only for the surest half, accuracy rises to about 90%, and for the surest 30% to 94%. A company could let the model handle the clear cases and send the rest to a person. This is often a better plan than a bigger model.

One of the strongest positive words is "and". That is no opinion at all. It probably reflects the way in which reviewers write praise. Such accidental signs work inside this dataset and may fail on other text.

## Limitations

- Film language is special. "Unpredictable" is praise for a story and a complaint about a car.
- Sarcasm, irony and mixed opinions are lost.
- The test sentences come from the same source and time as the training sentences.

## Ethical and commercial risks

- **Languages.** A tool that works only for English listens only to customers who write English. In Nepal that would leave out most people.
- **Using it on staff.** Scoring the mood of employees from their messages is an invasion of privacy, even if it is technically easy.
- **Public opinion.** People who write reviews are not a sample of all customers.
- **Commercial:** a business that reacts to a wrong trend can stop a good product. Always read a random sample of real reviews next to the chart.

## Possible deployment

Score the reviews every night. Show a weekly line with the number of reviews next to it. Send the reviews that the model finds clearly negative to the service team, and the unsure ones to a reader. Every month a person labels 100 random reviews, so that the accuracy is known and not hoped for.

## Questions to extend it

1. Add a third answer, "not sure". Which limits would you choose, and who would do the extra work?
2. Test the model on 30 product reviews that you write yourself. How much accuracy is lost?
3. How would you start for Romanized Nepali, where one word has many spellings?

**Source.** Pang, B. and Lee, L. (2005) 'Seeing stars: exploiting class relationships for sentiment categorization with respect to rating scales', *Proceedings of the 43rd Annual Meeting of the ACL*, pp. 115-124.
