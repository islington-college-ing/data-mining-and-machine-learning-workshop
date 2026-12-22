# Case study: product recommendation

> **Synthetic data.** The ratings were invented by a program for teaching. Nothing here describes a real shop.

**Task:** recommendation (ranking) · **Learning Outcomes:** LO2, LO3, LO4, LO5, LO6

## The problem

An online shop has more products than a visitor will ever look through. It can show five on the first page. Which five?

## Why it matters

Good suggestions help people find what they want and help small sellers to be seen. Poor ones waste the best place in the shop. The choice also shapes what becomes popular.

## Available data

`load("product_ratings")`: 4,349 ratings from 1 to 5, by 300 users on 60 products in five categories. About a quarter of the table is filled. In real shops well over 99% is empty, and most signs of interest are clicks and purchases, not stars.

**An empty cell does not mean "dislikes".** People rate what they chose to buy. This is called selection bias, and it affects both the training and the test.

## Features and target

There are no ordinary features. The input is the table of users and products.

- **To predict:** the products that a user would rate 4 or 5.
- **Test:** hide a quarter of each user's favourites and see whether they come back in the list.

## Suitable algorithms and why

- **Best sellers:** the same list for everybody. It is the baseline, and in many shops it is hard to beat.
- **Item-item similarity:** "people who liked this also liked that". It is easy to explain and can be prepared overnight.
- **Matrix factorization:** learns a hidden taste for each user (Koren, Bell and Volinsky, 2009). Strong when the table is large and nearly empty.
- **Content-based methods:** use facts about the product. Needed for new products.

## Implementation

Full version: [Week 11, recommendation and sentiment](../../week-11/notebooks/03_recommendation_and_sentiment.ipynb), with matrix factorization from scratch and the cold-start test.

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
from dmml.datasets import load

ratings = load("product_ratings")
u, i = ratings["user_id"].astype("category").cat.codes, ratings["product"].astype("category").cat.codes
names = ratings["product"].astype("category").cat.categories
R = np.zeros((u.max() + 1, i.max() + 1))
R[u, i] = ratings["rating"]
rng = np.random.default_rng(42)
hidden = (R >= 4) & (rng.random(R.shape) < 0.25)  # hide a quarter of the favourites
train = np.where(hidden, 0, R)
known = train > 0
centred = np.where(known, train - train.sum(1, keepdims=True) / known.sum(1, keepdims=True), 0)
length = np.linalg.norm(centred, axis=0) + 1e-9
similarity = centred.T @ centred / np.outer(length, length)
np.fill_diagonal(similarity, 0)

lists = {"random": rng.random(R.shape), "best sellers": np.tile(known.sum(0), (len(R), 1)).astype(float), "item-item cosine": centred @ np.maximum(similarity, 0)}
for name, score in lists.items():
    top = np.argsort(-np.where(known, -np.inf, score), axis=1)[:, :5]
    hits = np.take_along_axis(hidden, top, axis=1).sum(1)
    has = hidden.any(1)
    print(f"{name:17} precision@5 {hits[has].mean() / 5:.3f}, recall@5 {(hits[has] / hidden[has].sum(1)).mean():.3f}, "
          f"catalogue shown {len(np.unique(top)) / len(names):.0%}")
item = list(names).index("Tea and spices 01")
print("Bought Tea and spices 01? Also show:", ", ".join(names[np.argsort(-similarity[item])[:3]]))
```

**Output when we ran it:**

```text
random            precision@5 0.051, recall@5 0.117, catalogue shown 100%
best sellers      precision@5 0.047, recall@5 0.107, catalogue shown 20%
item-item cosine  precision@5 0.177, recall@5 0.405, catalogue shown 100%
Bought Tea and spices 01? Also show: Tea and spices 09, Tea and spices 08, Tea and spices 06
```

## Evaluation measures

- **Precision@5 and recall@5** for the list that is really shown.
- **Share of the catalogue shown**, also called coverage.
- **RMSE** only if you show the predicted stars. In the notebook, the method with the best list has the worst RMSE among the rating predictors.
- In the end, a **live test** with two groups of visitors.

## Results and interpretation

Similar items find about three and a half times as many hidden favourites as the list of best sellers (precision@5 of 0.177 against 0.047). In this data the best sellers are no better than a random list, because our synthetic users have strong and very different tastes. Do not expect that in a real shop.

The last column matters as much. The best-seller list shows only 20% of the catalogue to everyone. The personal lists bring every product in front of somebody.

A precision of 0.18 sounds low. But most users have only one or two hidden favourites, so even a perfect list could not reach 1. And a suggestion that the user has never seen counts as wrong, even if they would love it.

## Limitations

- Offline tests reward the model for repeating the past.
- New users and new products have no history. This is the cold-start problem.
- We do not know the time of each rating, so we cannot test "past predicts future".

## Ethical and commercial risks

- **Rich get richer.** Shown products get clicks, clicks bring more showing. A small producer never starts.
- **Sensitive guesses.** Suggestions can reveal an illness or a pregnancy to other people in the house.
- **Clicks are not happiness.** A system trained on clicks learns to tempt.
- **Commercial:** paid places mixed with honest suggestions cost trust. Mark them.

## Possible deployment

Calculate similarities at night and store ten candidates for each product. Filter out products that are sold out or already bought. Reserve one of the five places for new products. Test on 10% of visitors, and measure sales **and** returns, not only clicks.

## Questions to extend it

1. Require that at least three of the five products come from different categories. What does it cost in precision?
2. Add a new product with no ratings. How would you decide whom to show it to?
3. Replace ratings by "bought or not". What information is lost?

**Source.** Koren, Y., Bell, R. and Volinsky, C. (2009) 'Matrix factorization techniques for recommender systems', *Computer*, 42(8), pp. 30-37.
