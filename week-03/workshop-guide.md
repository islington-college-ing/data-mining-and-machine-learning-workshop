# Week 3 workshop guide

**Two hours in the lab.** Work in pairs. One person predicts what will happen **before** each cell is run, and the other checks. Swap at each checkpoint.

## Before you start

- Read sections 5.1, 5.5 and 5.6 of the [lecture notes](lecture-notes.md).
- Open the notebooks from the [Week 3 page](README.md).
- Notebooks 1 and 3 download two small real datasets on first use, so check your internet connection.
- Bring a calculator or use Python as one.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | A line by hand (Step 1) | Notebook 1, sections 4-5 |
| 0:15 | House prices with many features (Step 2) | Notebook 1, sections 6-8 |
| 0:35 | Learning rates (Step 3) | Notebook 2, sections 4-6 |
| 0:50 | Curves that overfit (Step 4) | Notebook 2, sections 7-8 |
| 1:00 | Short break | |
| 1:05 | One logistic prediction by hand (Step 5) | Notebook 3, sections 4-6 |
| 1:20 | Credit scoring on real data (Step 6) | Notebook 3, section 7 |
| 1:40 | Choose the threshold (Step 7) | Notebook 3, section 8 |
| 1:50 | Wrap-up questions | Below |

Section 9 of each notebook is for reading after class.

## Steps

### Step 1. A line by hand

Open [`01_linear_regression.ipynb`](notebooks/01_linear_regression.ipynb). Copy the five-row table on paper and calculate the slope **before** you run the cell.

**Expected output:** intercept 12 and slope 42 from all four methods. MAE 8, RMSE 8.485 and $R^2$ 0.98.

### Step 2. House prices with many features

Run sections 6 to 8. Before section 8, vote: which of the three formulas will win?

**Expected output:** test $R^2$ of about 0.74 for land only, 0.90 with all features, and 0.92 for the version with logged sizes.

**Checkpoint A.** Explain to another pair why bedrooms have a positive weight alone and a negative one together. Do not use the word "multicollinearity".

### Step 3. Learning rates

Open [`02_polynomial_and_gradient_descent.ipynb`](notebooks/02_polynomial_and_gradient_descent.ipynb). Run sections 4 to 6. Then add your own rate to the list `rates` and complete the table.

| Learning rate | Cost after 10 steps | Cost after 100 steps | Slow, good, stuck or diverging? |
|---:|---:|---:|---|
| 0.001 | | | |
| 0.1 | | | |
| 1.0 | | | |
| 1.02 | | | |
| Your choice: | | | |

**Checkpoint B.** Point to the picture that shows divergence, and say what you would change first.

### Step 4. Curves that overfit

Run sections 7 and 8. Change `PLOTS`.

**Expected output:** the error on new plots is lowest at degree 2, and becomes very large at degree 12.

**Checkpoint C.** Does more data help the straight line? Why?

### Step 5. One logistic prediction by hand

Open [`03_logistic_regression.ipynb`](notebooks/03_logistic_regression.ipynb). Calculate $z$, $p$ and the odds for the applicant in section 5 with a calculator. Then run sections 5 and 6.

**Expected output:** $p=0.25$, odds 0.333, and weights that match scikit-learn when the same small penalty is used.

### Step 6. Credit scoring on real data

Read the warning about the German data first. Then run section 7.

**Expected output:** the baseline has accuracy 0.700 and recall 0. The full model has accuracy near 0.78, recall near 0.50 and ROC-AUC near 0.80.

**Checkpoint D.** From the confusion matrix, calculate precision and recall yourself. How many bad loans were missed?

### Step 7. Choose the threshold

In section 8, change `THRESHOLD` and find the lowest cost.

| Threshold | Precision | Recall | Accuracy | Cost |
|---:|---:|---:|---:|---:|
| 0.50 | | | | |
| 0.30 | | | | |
| 0.167 | | | | |
| Your best: | | | | |

**Checkpoint E.** Your manager says "choose the most accurate one". Reply in two sentences, with numbers.

## Wrap-up questions

1. Which model from today could you explain to a customer? How would you do it?
2. When would you prefer MAE to RMSE?
3. Linear and logistic regression share one training rule. State it in words.
4. The German data is about 50 years old. What can we still learn from it, and what not?

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not download ...` | Check the internet connection. The message shows where to save the file by hand. |
| The cost becomes `inf` or `nan` | The learning rate is too large, or the features are not standardized |
| `ConvergenceWarning` | Standardize the numeric columns, or raise `max_iter` |
| `Input X contains NaN` | Add a `SimpleImputer` to the pipeline |
| Our weights differ slightly from scikit-learn | scikit-learn adds a small penalty by default, or gradient descent needs more steps |
| Precision is reported as 0 | The model predicted no positive case at this threshold |

## Before next week

- Finish the beginner and intermediate [exercises](exercises/exercises.md).
- Read Géron (2019), chapter 10, up to the section on implementing networks with Keras.
- Make sure you can explain this sentence: *logistic regression is one artificial neuron with a sigmoid.*
