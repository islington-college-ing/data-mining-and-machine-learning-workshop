# Week 7: Association rule mining

[Course home](../README.md) · Previous: [Week 6](../week-06/README.md) · Next: [Week 8](../week-08/README.md)

**In one line:** how to find products that are bought together, and how to tell a real pattern from a lucky one.

**Learning Outcomes:** LO3, LO4, LO6

## Do it in this order

| Step | What | Time |
|---:|---|---:|
| 1 | Read the [lecture notes](lecture-notes.md) | 75 min |
| 2 | Follow the [workshop guide](workshop-guide.md) with the notebooks below | 2 h |
| 3 | Try the [exercises](exercises/exercises.md) | 2 h |
| 4 | Check the [solutions](solutions/solutions.ipynb) | 30 min |

## Notebooks

**In class:** the lecturer uses the [Week 7 lab slides](../slides/week-07-lab-association-rule-mining.pptx), with each step to follow.

| Notebook | What you do | Open in Colab |
|---|---|---|
| [1. Apriori and FP-Growth](notebooks/01_apriori_and_fp_growth.ipynb) | Mine five receipts by hand and in code, draw an FP-tree, compare speed | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-07/notebooks/01_apriori_and_fp_growth.ipynb) |
| [2. Market basket analysis](notebooks/02_market_basket_analysis.ipynb) | Mine 9,835 real receipts, draw a product network, test the rules on new receipts | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-07/notebooks/02_market_basket_analysis.ipynb) |

## Topics covered

Market basket analysis · itemsets · support, confidence, lift, leverage and conviction · the Apriori property · candidate generation and pruning · FP-Growth and the FP-tree · rule generation · redundant and spurious rules · choosing limits · product networks · testing rules on held-out data · recommendation

## Datasets

`groceries` (real, downloaded once) and `nepal_baskets` (synthetic). See the [dataset catalogue](../docs/dataset-catalog.md).

## Interactive lab

Open the [interactive labs](../interactive-labs/README.md) and use the association rules lab to move the support, confidence and lift limits live.
