# Week 8 workshop guide

**Two hours in the lab.** Work in pairs. One person types and the other checks, then swap at each checkpoint.

## Before you start

- Read sections 5 and 8 of the [lecture notes](lecture-notes.md).
- Bring one model result from an earlier week. You will judge it again at the end.
- `german_credit` (a small file) downloads by itself the first time notebook 2 runs.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | Metrics by hand from ten payments (Step 1) | Paper, notebook 1, sections 3-6 |
| 0:20 | Rare fraud and the cost of an alarm (Step 2) | Notebook 1, sections 7-8 |
| 0:40 | How lucky can one split be? (Step 3) | Notebook 2, sections 4-7 |
| 1:00 | Short break | |
| 1:05 | Bias, variance and a fair comparison (Step 4) | Notebook 2, section 8 |
| 1:20 | Regularization and tuning (Step 5) | Notebook 3, sections 4-7 |
| 1:40 | Turn noise into a "result" (Step 6) | Notebook 3, section 8 |
| 1:50 | Wrap-up: judge your earlier result | Below |

## Steps

### Step 1. Metrics by hand

Open [`01_metrics_and_thresholds.ipynb`](notebooks/01_metrics_and_thresholds.ipynb) and run the first cell.

**Expected output:** `Workshop code found.`

Look at the ten payments. On paper, fill in the confusion matrix for threshold **0.3**, and calculate precision and recall. Then set `THRESHOLD = 0.3` in section 4, run the cell and check. Set it back to 0.5.

**Expected output for 0.5:** TP 3, FP 2, FN 1, TN 4. AUC 0.833.

**Checkpoint A.** The AUC did not change when you moved the threshold. Why?

### Step 2. The cost of an alarm

Run sections 7 and 8. Then change the two costs and record what happens. Remember that all costs here are assumptions.

| Missed fraud (Rs) | False alarm (Rs) | Chosen threshold | Frauds caught | False alarms |
|---:|---:|---:|---:|---:|
| 5,000 | 100 | | | |
| 5,000 | 1,000 | | | |
| 20,000 | 100 | | | |

**Checkpoint B.** Tell your partner which way the threshold moves when false alarms become more expensive, and why.

### Step 3. How lucky can one split be?

Open [`02_validation_and_bootstrap.ipynb`](notebooks/02_validation_and_bootstrap.ipynb). **Before** you run section 7, guess the lowest and highest AUC that you will see from 150 random splits of the same data.

**Expected output:** about 0.67 to 0.85 on German credit for single splits, and a much narrower range for 5-fold means.

**Checkpoint C.** Read the bootstrap interval aloud as one full sentence that a manager would understand.

### Step 4. Bias, variance and a fair comparison

Run section 8. Change `ROWS` to 60, then `NOISE` to 0.2. Record the best degree each time.

| ROWS | NOISE | Best degree | Variance at degree 12 |
|---:|---:|---:|---:|
| 20 | 0.5 | | |
| 60 | 0.5 | | |
| 20 | 0.2 | | |

Then read the model comparison. **Expected output:** the naive and the corrected p-values disagree about the random forest and agree about the single tree.

**Checkpoint D.** Why must both models see the same folds?

### Step 5. Regularization and tuning

Open [`03_regularization_and_tuning.ipynb`](notebooks/03_regularization_and_tuning.ipynb) and run sections 4 to 7. The grid search takes about 10 seconds.

**Expected output:** the model without a penalty has the lowest training error and the highest test error of the four. Grid search, random search and the default SVM settings all score nearly the same.

**Checkpoint E.** Find a column that lasso set to 0 and ridge kept. What does that mean, and what does it *not* mean?

### Step 6. Turn noise into a "result"

Run the noise cell in section 8.

**Expected output:** an AUC of about 0.94 from pure noise when columns are selected before cross-validation, and about 0.5 when they are selected inside the pipeline.

**Checkpoint F.** Explain the mistake in one sentence without using the word "leakage".

## Wrap-up questions

Take the result that you brought from an earlier week.

1. Which metric did you use? Would you choose the same one today?
2. How large is the uncertainty? Give a spread or an interval.
3. Did any preparation step see the test data?
4. Rewrite the result as one honest sentence.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not download german_credit.csv` | Follow the message: open the address in a browser and save the file in the folder shown |
| `Only one class is present in y_true` with ROC-AUC | A fold or a resample has no positives. Use stratified folds, or skip that resample as in notebook 2. |
| `ConvergenceWarning` from lasso | Scale the features and raise `max_iter` |
| `FutureWarning` about `C` in `LogisticRegression` | You set `C` in a new scikit-learn version (1.10 or later), which prefers `alpha`, equal to 1 divided by `C`. The warning does not change results. |
| Notebook 3 is slow | Lower the number of samples in `optimism(100, 12)` to 4 |
| Many small models run slowly on a computer with many cores | Keep the line that sets `OMP_NUM_THREADS` to 1, and run it before NumPy is imported |
| Your p-values differ slightly | Small differences between versions are normal. The conclusion should be the same. |

## Before next week

- Finish the beginner and intermediate [exercises](exercises/exercises.md).
- Read Géron (2019), chapter 8.
- Think about this question: a table has 1,000 columns and 180 rows. What could go wrong with everything you learned today?
