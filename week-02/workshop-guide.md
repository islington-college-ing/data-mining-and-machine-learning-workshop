# Week 2 workshop guide

**Two hours in the lab.** Work in pairs. One person is the *analyst* and the other is the *bank manager* who asks "why?". Swap at each checkpoint.

## Before you start

- Read sections 5.1, 5.3 and 5.8 of the [lecture notes](lecture-notes.md).
- Open the notebooks from the [Week 2 page](README.md). No download is needed for the workshop.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | Agree the business question and the costs (Step 1) | Notebook 1, sections 3-5 |
| 0:15 | Data understanding and the first model (Step 2) | Notebook 1, section 6 |
| 0:35 | Evaluation, costs and deployment (Step 3) | Notebook 1, sections 7-9 |
| 0:55 | Short break | |
| 1:00 | Clean the messy table (Step 4) | Notebook 2, section 6.1 |
| 1:15 | Missing values and scaling (Step 5) | Notebook 2, sections 4, 5, 6.2 and 6.3 |
| 1:30 | Catch the leak (Step 6) | Notebook 2, section 7 |
| 1:42 | Change the pipeline (Step 7) | Notebook 2, section 8 |
| 1:52 | Wrap-up questions | Below |

## Steps

### Step 1. Agree the business question

Open [`01_crisp_dm_walkthrough.ipynb`](notebooks/01_crisp_dm_walkthrough.ipynb) and run sections 3 to 5. Before running section 5, the manager decides: how many good customers may we refuse to avoid one default?

**Expected output:** `Threshold: 0.167`

**Checkpoint A.** Say the business goal and the data mining goal in one sentence each. They must be different sentences.

### Step 2. Understand the data, then model

Run section 6. Stop at the table of quality rules and guess what caused each problem.

**Expected output:** 163 people who would have started work before age 14, and 916 loans with an instalment above the income. After the return to phase 3, the validation ROC-AUC of logistic regression rises from 0.775 to 0.796.

**Checkpoint B.** Point to the moment when the project went back a phase. What was learned, and what changed?

### Step 3. Evaluate and deploy

Run sections 7 to 9. In section 8, try the manager's own cost ratio.

**Expected output:** test ROC-AUC near 0.784, and a new application with an estimated risk near 14%.

**Checkpoint C.** Explain to another pair why the policy with the best accuracy was not chosen.

### Step 4. Clean the messy table

Open [`02_cleaning_and_preprocessing.ipynb`](notebooks/02_cleaning_and_preprocessing.ipynb). Run only the cell that prints the twelve listings. **On paper**, list every problem you can see. Then run the rest of section 6.1.

**Expected output:** ten rows remain, two ages are blank, and listing L11 is marked `ask`.

**Checkpoint D.** Which duplicate did you miss at first? Why was it hidden?

### Step 5. Missing values and scaling

Run sections 4 and 5, then 6.2 and 6.3.

**Checkpoint E.** Which of the three kinds of missing data can be repaired from inside the table? Show the number that proves it.

### Step 6. Catch the leak

Before running section 7, cover the screen and vote: how high can a model score on random numbers?

**Expected output:** about 0.96 with leakage and about 0.48 without it.

**Checkpoint F.** Explain experiment B with the words "the same person".

### Step 7. Change the pipeline

In section 8, change one part at a time and fill in this table.

| Imputer | Scaler | Model | Test ROC-AUC |
|---|---|---|---:|
| Median + indicator | Standard | Logistic regression | |
| KNN (10) | Standard | Logistic regression | |
| Median + indicator | `"passthrough"` | KNN (25) | |
| Median + indicator | Min-max | KNN (25) | |
| Median + indicator | Robust | KNN (25) | |

## Wrap-up questions

1. Which phase would take the longest in your workplace, and why?
2. Which gave the biggest improvement this week: a better algorithm, a better feature or a better threshold?
3. The model refuses about half of all applicants at the chosen threshold. Would you deploy it?
4. Name one leak that no pipeline can prevent.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ValueError: Input X contains NaN` | A numeric column went to the model without an imputer. Check the column lists in `ColumnTransformer`. |
| `could not convert string to float` | A text column was sent to the numeric steps, or left out of the encoder |
| `Found unknown categories` | Use `OneHotEncoder(handle_unknown="ignore")` |
| "None" in `collateral` appears as missing | You used `pd.read_csv` directly. Use `load("nepal_loans")`. |
| A saved model gives a version warning | It was saved with another version of scikit-learn. Train it again. |
| `ConvergenceWarning` from logistic regression | Scale the numeric columns, or raise `max_iter` |

## Before next week

- Finish the beginner and intermediate [exercises](exercises/exercises.md).
- Read Géron (2019), chapter 4, up to the end of *Polynomial Regression*.
- Refresh the slope of a curve (the derivative). Week 3 uses it.
