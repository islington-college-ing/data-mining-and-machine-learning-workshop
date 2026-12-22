# Case study: retail segments and shopping baskets

> **Synthetic data.** The shoppers and receipts were invented by a program for teaching. Nothing here describes a real shop or real customers in Nepal.

**Task:** clustering, then association rules · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

A supermarket chain sends the same offer to everybody, and puts products on shelves by habit. It asks two questions. What kinds of shoppers do we have? And what do people buy together?

## Why it matters

The same discount is wasted on a person who would have come anyway, and is too small for a person who has left. Good groups and good rules save money and make shopping easier.

## Available data

- `load("nepal_retail_customers")`: 900 synthetic shoppers.
- `baskets("nepal_baskets")`: 3,000 synthetic receipts.

The two tables are **not linked**. In a real shop, a loyalty card would connect them, and that raises a privacy question that the separate tables do not have.

## Features and target

There is no target, because both tasks are unsupervised.

- **Segments:** days since the last visit, visits a year, average basket and online share. Money and counts are very uneven, so we take logarithms and then standardize. Yearly spending is left out because it is visits times basket, and would count the same facts twice.
- **Baskets:** each receipt becomes a row of yes or no for each product.
- `true_segment` is a hidden answer. We use it only **after** clustering, as a check.

## Suitable algorithms and why

- **K-Means:** fast, and each group has a centre that is easy to describe. It suits round groups of similar size.
- **Hierarchical clustering or DBSCAN:** try these if groups are nested, or if you want outliers marked.
- **FP-Growth:** finds the same frequent sets as Apriori with fewer passes over the data.

## Implementation

Full versions: [Week 6, customer segmentation](../../week-06/notebooks/03_customer_segmentation.ipynb) and [Week 7, market basket analysis](../../week-07/notebooks/02_market_basket_analysis.ipynb).

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from dmml.datasets import baskets, load
import pandas as pd

# Part 1: who are the shoppers?
shoppers = load("nepal_retail_customers")
Z = shoppers[["recency_days", "visits_per_year", "avg_basket_npr"]].apply(np.log)
Z = StandardScaler().fit_transform(Z.assign(online=shoppers["online_share"]))
for k in range(2, 7):
    labels = KMeans(k, n_init=10, random_state=42).fit_predict(Z)
    print(f"k={k}: silhouette {silhouette_score(Z, labels):.3f}")
shoppers["group"] = KMeans(4, n_init=10, random_state=42).fit_predict(Z)
print(shoppers.groupby("group")[["recency_days", "visits_per_year", "avg_basket_npr", "online_share"]].median().round(2).to_string())
print(f"Agreement with the hidden answer (adjusted Rand index): {adjusted_rand_score(shoppers['true_segment'], shoppers['group']):.3f}")

# Part 2: what do they buy together?
encoder = TransactionEncoder()
receipts = baskets("nepal_baskets")
table = pd.DataFrame(encoder.fit(receipts).transform(receipts), columns=encoder.columns_)
rules = association_rules(fpgrowth(table, min_support=0.05, use_colnames=True), metric="lift", min_threshold=1.5)
pairs = rules[(rules["antecedents"].map(len) == 1) & (rules["consequents"].map(len) == 1)].nlargest(6, "lift")
for r in pairs.itertuples():
    print(f"{next(iter(r.antecedents))} -> {next(iter(r.consequents))}: support {r.support:.3f}, confidence {r.confidence:.2f}, lift {r.lift:.2f}")
```

**Output when we ran it:**

```text
k=2: silhouette 0.515
k=3: silhouette 0.644
k=4: silhouette 0.705
k=5: silhouette 0.542
k=6: silhouette 0.480
       recency_days  visits_per_year  avg_basket_npr  online_share
group                                                             
0             123.0              4.0          4243.5          0.24
1               5.0             95.0           666.0          0.04
2              13.0             34.0          2294.0          0.80
3              18.0             16.0          6577.0          0.10
Agreement with the hidden answer (adjusted Rand index): 1.000
Potatoes -> Onions: support 0.104, confidence 0.58, lift 3.43
Onions -> Potatoes: support 0.104, confidence 0.61, lift 3.43
Tomatoes -> Onions: support 0.090, confidence 0.58, lift 3.40
Onions -> Tomatoes: support 0.090, confidence 0.53, lift 3.40
Lentils -> Rice: support 0.140, confidence 0.71, lift 3.33
Rice -> Lentils: support 0.140, confidence 0.66, lift 3.33
```

## Evaluation measures

- **Silhouette**, from -1 to 1. High means that shoppers are close to their own group and far from the next.
- **Stability:** does a new sample give the same groups?
- **Lift** for rules. Lift above 1 means that the items are bought together more often than chance would give.
- **Use:** can the shop do something different for each group? If not, the groups are only a picture.

## Results and interpretation

The silhouette is highest at four groups (about 0.71). They are easy to name: rare visitors who come after about four months, frequent neighbours with small baskets, online shoppers, and monthly bulk buyers. K-Means recovered our hidden groups **perfectly**. Expect nothing like this in real life. We made the groups clearly separate.

For baskets, potatoes, onions and tomatoes go together with a lift of about 3.4, and rice and lentils with a lift of about 3.3. A rule such as "lentils to rice" with confidence 0.71 means that 71% of receipts with lentils also have rice. These rules are planted, and most cooks could have told us. A real project is judged by the rules that people did **not** know and can use.

## Limitations

- The number of groups is a choice, not a fact of nature.
- Groups change with the season. A festival month would mix them.
- "Bought together" does not mean "one causes the other". A discount on rice may not sell more lentils, because people buy both anyway.

## Ethical and commercial risks

- **Sensitive guesses.** Baskets can reveal an illness, a pregnancy or a religion. Decide which guesses are forbidden, before you look.
- **Unfair prices.** Showing higher prices to groups who do not compare is legal in some places and angers people everywhere.
- **Commercial:** moving shelves for a weak rule costs work, and offering a discount on items that sell anyway simply loses money.

## Possible deployment

Refresh the groups every three months. Give each group a plain name, one owner and one action. Test every action against a control group that gets nothing. Test a shelf change in two shops before all of them.

## Questions to extend it

1. Remove `online_share`. Do you still find four groups?
2. Which rules disappear if you ask for a lift of at least 3?
3. Predict the group of a **new** customer after two visits. What would you use as features? (This joins clustering and classification.)
