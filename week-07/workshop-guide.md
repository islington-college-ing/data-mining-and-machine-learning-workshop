# Week 7 workshop guide

**Two hours in the lab.** Work in pairs. One person types and the other checks, then swap at each checkpoint.

## Before you start

- Read sections 5, 6 and 8 of the [lecture notes](lecture-notes.md).
- Bring pen and paper, and a supermarket receipt if you have one.
- The groceries file (about 0.5 MB) is downloaded the first time you use it.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | Apriori by hand (Step 1) | Paper, then notebook 1, sections 4-6 |
| 0:20 | The FP-tree (Step 2) | Notebook 1, section 6 |
| 0:35 | Speed as support falls (Step 3) | Notebook 1, sections 7-8 |
| 0:50 | Real receipts: rules and network (Step 4) | Notebook 2, sections 4-6 |
| 1:15 | Short break | |
| 1:20 | Are the rules real? (Step 5) | Notebook 2, section 7 |
| 1:40 | Planted groups (Step 6) | Notebook 2, section 8 |
| 1:50 | Wrap-up questions | Below |

## Steps

### Step 1. Apriori on paper

Use the five receipts at the start of section 8 in the notes. Cover the answers. Find all itemsets with a count of at least 2. Then run sections 4 to 6 of [`01_apriori_and_fp_growth.ipynb`](notebooks/01_apriori_and_fp_growth.ipynb) and compare.

**Expected output:** 9 frequent itemsets. Two triples are pruned without counting.

**Checkpoint A.** Lentils ⇒ Oil and Rice ⇒ Lentils both have a confidence of 0.75. Explain to your partner why only one of them is useful.

### Step 2. Draw the tree

Before you run the FP-tree cell, draw the tree yourself. Then run it.

**Expected output:** lentils with count 4 under the root, and a separate short branch for rice then tea.

**Checkpoint B.** Point to the two oil nodes. Add up their counts. What does the total mean?

### Step 3. Race the algorithms

Run section 7. It takes about 15 seconds. Then change `MIN_SUPPORT` in section 8 and fill in the table.

| Minimum support | Pairs counted | Triples counted | Frequent triples |
|---:|---:|---:|---:|
| 0.01 | | | |
| 0.02 | | | |
| 0.005 | | | |

**Expected output:** all four implementations report 122 itemsets at 2% support, and "identical" is `True` each time.

### Step 4. Mine real receipts

Open [`02_market_basket_analysis.ipynb`](notebooks/02_market_basket_analysis.ipynb) and run sections 4 to 6.

**Expected output:** 586 rules at 0.5% support, and fewer after redundant ones are removed.

**Checkpoint C.** Choose one rule from the lift table and one from the leverage table. For each, say what the shop could do and what could go wrong.

### Step 5. Test the rules

Run section 7. **Before** you look at the third chart, predict whether the dots will sit on, above or below the dashed line.

**Checkpoint D.** Explain why 80 rules appear in shuffled data at 0.2% support, although no real link exists.

### Step 6. Planted groups

Run section 8, then change `LIFT` and `SUPPORT`.

| Support | Lift | Groups found | Which planted group broke or joined? |
|---:|---:|---:|---|
| 0.02 | 2.5 | | |
| 0.02 | 1.5 | | |
| 0.02 | 5 | | |
| 0.05 | 2.5 | | |

## Wrap-up questions

1. Which matters more for a small shop: support or lift? Why?
2. The rules worked well on the synthetic shop and hardly helped on the real one. What does that say about demonstrations by software sellers?
3. What would you need to know before you link these rules to customer names?

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'mlxtend'` | Run `pip install mlxtend`, or follow the [setup guide](../docs/setup-guide.md) |
| `TypeError` about `num_itemsets` | You have an older mlxtend. Run `pip install -U mlxtend`. |
| `Could not download groceries.csv` | Check the connection. The message shows where to save the file by hand. |
| The kernel runs for minutes or runs out of memory | Support is too low. Raise it and try again. |
| No rules found | Lower the support first, then the confidence |
| The network plot is unreadable | Raise the lift limit |

## Before next week

- Finish the beginner and intermediate [exercises](exercises/exercises.md).
- Read Zaki and Meira (2020), chapter 22, on assessing classifiers.
