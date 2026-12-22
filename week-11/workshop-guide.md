# Week 11 workshop guide

**Two hours in the lab.** Work in pairs. One person types and the other checks, then swap at each checkpoint.

## Before you start

- Read sections 5 and 8 of the [lecture notes](lecture-notes.md).
- Run the first five cells of [notebook 4](notebooks/04_transfer_learning_and_automl.ipynb) at home if your connection is slow. They download about 30 MB once.
- Bring your coursework idea. You will use it in the last step.

There are four notebooks and two hours, so this plan uses the most important parts. Finish the rest at home.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | Shapley values with paper and pencil (Step 1) | Paper, notebook 1, section 5 |
| 0:15 | Explain one refusal (Step 2) | Notebook 1, sections 4 and 6 |
| 0:35 | Fairness hearing (Step 3) | Notebook 1, sections 7 and 8 |
| 0:55 | Short break | |
| 1:00 | Money decides the threshold (Step 4) | Notebook 2, sections 4 to 8 |
| 1:20 | Few labels, and one leak (Step 5) | Notebook 4, sections 6 and 7 |
| 1:40 | Drift, then a model card for your own project (Step 6) | Notebook 4, section 8, and paper |
| 1:55 | Wrap-up questions | Below |

*Notebook 3 (recommendation and sentiment) is homework, or an extra session of about one hour.*

## Steps

### Step 1. Shapley values by hand

Take the table in [Example 1](lecture-notes.md#example-1-shapley-values-for-three-features). Cover the answer. Each partner calculates three of the six orders. Then open [`01_explainability_and_fairness.ipynb`](notebooks/01_explainability_and_fairness.ipynb), run the first cell and section 5.

**Expected output:** `Workshop code found.` Then Shapley values of -8.33, 14.67 and -4.33.

**Checkpoint A.** Why does the share of income change from order to order?

### Step 2. Explain one refusal

Run sections 4 and 6. Choose another person: change `-5` in `np.argsort(risk)[-5]` to `-20`.

**Expected output:** test ROC-AUC of about 0.79 for **both** the forest and the logistic regression. The SHAP values and the LIME-style effects have the same sign for the largest features.

Write three sentences for this customer in plain English. No numbers from the chart, no promise about what would change the decision.

**Checkpoint B.** Read your sentences to another pair. Would the customer understand them? Did you claim a cause?

### Step 3. Fairness hearing

Run sections 7 and 8. Then hold a five-minute hearing. One person speaks for the bank, one for young applicants. If you are three, the third is the judge. Each side may use **one** number from the notebook.

**Expected output:** at a limit of 0.4, applicants of 25 or under are approved about 13 percentage points less often.

| Threshold | Cost per loan | Approved | Parity gap | Opportunity gap | Who is happy? |
|---:|---:|---:|---:|---:|---|
| 0.20 | | | | | |
| 0.30 | | | | | |
| 0.40 | | | | | |
| 0.50 | | | | | |

**Checkpoint C.** Why do we refuse to draw a conclusion about women and men from this dataset?

### Step 4. Money decides the threshold

Open [`02_fraud_and_predictive_maintenance.ipynb`](notebooks/02_fraud_and_predictive_maintenance.ipynb). Run it to the end of section 8. Set `REVIEW_COST` to 500, run everything again from that cell, and note what changes.

**Expected output at Rs 150:** 30 alerts at a threshold of 0.5, and about 70 alerts for "risk x amount". The second loses less money, although about half of its alerts are wrong.

| Review cost (Rs) | Policy | Alerts | Precision | Recall | Loss (Rs) |
|---:|---|---:|---:|---:|---:|
| 150 | threshold 0.5 | | | | |
| 150 | risk x amount | | | | |
| 500 | threshold 0.5 | | | | |
| 500 | risk x amount | | | | |

**Checkpoint D.** A manager says: "Half of your alerts are wrong, so the model is broken." Answer in two sentences.

### Step 5. Few labels, and one leak

Open [`04_transfer_learning_and_automl.ipynb`](notebooks/04_transfer_learning_and_automl.ipynb) and start "Run all". It needs one to two minutes. While you wait, read `suspicious_pipeline` in section 7 and find the mistake **without** running it.

**Expected output:** with 20 labels per class, transfer reaches about 0.92 and the network from scratch about 0.90. The suspicious code scores about 0.9 on **pure noise**. The corrected code scores about 0.5.

**Checkpoint E.** Explain the leak to your partner in one sentence. Then name one habit that would have caught it.

### Step 6. Drift, and a model card for your project

Look at the drift chart in section 8. Then take a sheet of paper and write a model card for your coursework idea.

| Part | Your answer |
|---|---|
| Purpose, and who uses it | |
| Data: source, date, licence, who is missing | |
| Target: what does the label **really** measure? | |
| Baseline and main measure | |
| Cost of a false alarm, cost of a miss | |
| Groups to check | |
| Forbidden uses | |
| What would you monitor, and when would you switch it off? | |

**Checkpoint F.** Swap cards with another pair. Find one missing risk in theirs.

## Wrap-up questions

1. Which advanced method today was **not** worth its extra cost? How do you know?
2. What is the difference between "the model used your late payments" and "your late payments caused the refusal"?
3. You may use an AI assistant for your coursework code, if the assessment rules allow it. What will you check before you hand it in?

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'dmml'` | Run the setup cell at the top of the notebook first |
| `ModuleNotFoundError: No module named 'shap'` | Install the packages from the [setup guide](../docs/setup-guide.md), then restart the kernel |
| Download of Fashion-MNIST fails | Read the message. It shows the address and the folder to save the file in. |
| Notebook 4 is slow | Close other programs. In the experiment, use `for n in (5, 20)` and `range(2)`. |
| Your neural network numbers differ a little | Normal. Results depend on the processor and the TensorFlow version. The order of the methods matters more. |
| A SHAP array has another shape | Older versions of `shap` arrange classes differently. Use the version in `requirements.txt`. |

## Before next week

- Finish notebook 3 and the beginner and intermediate [exercises](exercises/exercises.md).
- Read two case studies and note one idea that you can use.
- Bring your model card. Week 12 turns it into a project plan.
- Read the [assessment guide](../docs/assessment-guide.md).
