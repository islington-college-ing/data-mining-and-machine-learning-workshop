# Week 5 workshop guide

**Two hours in the lab.** Work in pairs. One person types and the other checks, then swap at each checkpoint.

## Before you start

- Read sections 5 and 8 of the [lecture notes](lecture-notes.md).
- Bring a calculator or use Python as one. You will do one split by hand.
- `telco_churn` (about 1 MB) downloads by itself the first time notebook 3 runs.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | Play "twenty questions", then one split by hand (Step 1) | Paper, notebook 1, sections 3-5 |
| 0:20 | Grow, read and prune a tree (Step 2) | Notebook 1, sections 6-8 |
| 0:45 | Average many trees (Step 3) | Notebook 2, sections 4-7 |
| 1:05 | Short break | |
| 1:10 | The importance trap (Step 4) | Notebook 2, section 8 |
| 1:20 | Boosting step by step (Step 5) | Notebook 3, sections 4-7 |
| 1:45 | The model competition (Step 6) | Notebook 3, sections 7-9 |
| 1:55 | Wrap-up questions | Below |

## Steps

### Step 1. One split by hand

Open [`01_decision_trees.ipynb`](notebooks/01_decision_trees.ipynb) and run the first cell.

**Expected output:** `Workshop code found.`

Look at the table of ten bookings. On paper, calculate the information gain of `booked`. Then run section 5.

**Expected output:** `deposit` 0.610, `season` 0.020, `booked` 0.125.

**Checkpoint A.** Explain to your partner why the gain for `season` is nearly 0.

### Step 2. Grow, read and prune

Run section 6. Follow one booking from the root to a leaf with your finger. Run section 7.

**Expected output:** our tree and scikit-learn give the same predictions. The best depth is small (4 on our computer), and the full tree has several hundred leaves.

In section 8, change `MIN_SAMPLES_LEAF` and record the results:

| MIN_SAMPLES_LEAF | Leaves | Training AUC | Test AUC |
|---:|---:|---:|---:|
| 1 | | | |
| 30 | | | |
| 100 | | | |

**Checkpoint B.** Which row overfits? How can you tell from two numbers?

### Step 3. Average many trees

Open [`02_bagging_and_random_forest.ipynb`](notebooks/02_bagging_and_random_forest.ipynb) and run sections 4 to 7. **Before** you run section 6, guess how much better 200 trees will be than one.

**Expected output:** test AUC of about 0.63 for one deep tree and about 0.76 for bagging. The out-of-bag AUC is close to the test AUC.

**Checkpoint C.** Point to bias and to variance on the three-panel chart in section 5.

### Step 4. The importance trap

Run section 8. Find the random number in both charts.

**Expected output:** it ranks near the top by impurity importance and near zero by permutation importance.

**Checkpoint D.** In one sentence, tell a bank manager why the first chart is misleading.

### Step 5. Boosting step by step

Open [`03_boosting_and_xgboost.ipynb`](notebooks/03_boosting_and_xgboost.ipynb) and run sections 4 and 5. Check one row of the gradient boosting table by hand. Then run the learning-rate part of section 7.

**Checkpoint E.** On the learning-rate chart, show where the model with rate 0.5 should have stopped.

### Step 6. The model competition

Run the rest of section 7 and fill in the table. Add your own opinion in the last column.

| Model | ROC-AUC | Recall | Training time (s) | Could you explain a decision to a customer? |
|---|---:|---:|---:|---|
| Logistic regression | | | | |
| Single tree, depth 5 | | | | |
| Random forest | | | | |
| Gradient boosting | | | | |
| XGBoost | | | | |

**Expected output:** the best five models are within about 0.01 AUC of each other. The interval for XGBoost against logistic regression touches or includes 0.

## Wrap-up questions

1. Which model would you give to the telecom company, and what is your strongest piece of evidence?
2. Bagging and boosting both use many trees. What is the main difference?
3. When would you choose one small tree, even if it scores lower?

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'xgboost'` | Run the setup cell first in Colab. On a laptop, run `pip install xgboost`, then restart the kernel. |
| On a Mac, XGBoost reports a missing `libomp` library | Install it with `brew install libomp`, or use Colab |
| `Could not download telco_churn.csv` | Follow the message: open the address in a browser and save the file in the folder shown |
| Importance or bagging cells are slow | Lower the number of trees to 50 while you explore |
| Your numbers differ in the third decimal | Library versions differ slightly. The order of the models should be similar, but the top few may swap places. |
| `ValueError: Must have at least 1 validation dataset for early stopping` | Pass `eval_set=[(X_val, y_val)]` to `fit` when you set `early_stopping_rounds` |

## Before next week

- Finish the beginner and intermediate [exercises](exercises/exercises.md).
- Read Géron (2019), chapter 9, up to the end of the section on DBSCAN.
- Think about this question: how would you group customers if nobody had given you any labels?
