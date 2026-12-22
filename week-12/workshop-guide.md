# Week 12 workshop guide

**Two hours in the lab.** Work in groups of three or four. In the first hour you study a finished project. In the second hour you plan your own.

## Before you start

- Read sections 5 and 13 of the [lecture notes](lecture-notes.md).
- Bring the model card that you wrote in [Week 11](../week-11/workshop-guide.md).
- Bring one question about the coursework or the examination.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | Expected gain by hand (Step 1) | Paper |
| 0:15 | Read the worked capstone like an examiner (Step 2) | Notebook 2 |
| 0:40 | Change an assumption (Step 3) | Notebook 2, phase 5 |
| 0:50 | Use the application (Step 4) | `week-12/app/app.py` |
| 1:00 | Short break | |
| 1:05 | One-page plan, then start your copy of the template (Step 5) | Paper, notebook 1 |
| 1:30 | Two-minute pitch and peer feedback (Step 6) | Your group |
| 1:45 | One examination question (Step 7) | Paper |
| 1:55 | Wrap-up questions | Below |

## Steps

### Step 1. Expected gain by hand

A call costs Rs 60 and saves one cancellation in four. Calculate the expected gain for each guest. Whom do you phone first?

| Guest | Chance of cancelling | Booking value (Rs) | Expected gain (Rs) | Phone? |
|---|---:|---:|---:|:-:|
| A | 0.60 | 3,000 | | |
| B | 0.20 | 20,000 | | |
| C | 0.10 | 2,000 | | |

**Expected answer:** A = 390, B = 940, C = -10. Phone B first, then A. Do not phone C.

**Checkpoint A.** Guest A is three times more likely to cancel than guest B. Why is B first?

### Step 2. Read the worked capstone like an examiner

Open [`02_worked_capstone.ipynb`](notebooks/02_worked_capstone.ipynb) and choose "Run all". It needs less than a minute. Then read it with this table.

| Look for | Found it? Where? | Strong or weak? |
|---|---|---|
| A decision and a person | | |
| A baseline that is used today | | |
| A test of an idea that did not help | | |
| A measure in real units | | |
| Uncertainty | | |
| A loop back to an earlier phase | | |
| A risk that belongs to this project only | | |

**Expected output:** logistic regression has a cross-validated ROC-AUC of about 0.756. With 87 calls, the manager's rule keeps about Rs 148,000 and the model about Rs 287,000.

**Checkpoint B.** The manager's rule has the higher precision. Why does it keep less money?

### Step 3. Change an assumption

Go to phase 5. Change `SAVE_RATE` in the cell that starts with `CALL_COST, SAVE_RATE`, then run that cell and the next one.

| `SAVE_RATE` | Calls that should pay | Gain of "every call that should pay" | Gain of the manager's rule | Is the model still better? |
|---:|---:|---:|---:|---|
| 0.25 | | | | |
| 0.10 | | | | |
| 0.02 | | | | |

**Expected output:** with 0.10, about 630 calls should pay and they keep about Rs 232,000. With 0.02, about 290 calls keep about Rs 25,000, and the manager's rule keeps about Rs 7,000. Set it back to 0.25 when you finish.

**Checkpoint C.** Which conclusion survives every row? Which one does not?

### Step 4. Use the application

On your own computer, run this from the top folder of the repository:

```bash
streamlit run week-12/app/app.py
```

1. Leave every value as it is and read the result.
2. Change the deposit from None to Full. What happens to the chance of cancelling?
3. Enter 40,000 as the price per night and 25 nights. Read the warning. The model still gives an answer. Would you trust it?

**Expected output:** at first about 30%, and an expected gain of about Rs 626. With a full deposit, about 6%. For the strange booking the model says about 0%, and the screen warns you not to rely on it.

*In Google Colab you cannot open this application directly. Watch the demonstration on the projector.*

**Checkpoint D.** Name one thing that this screen should tell the receptionist and does not.

### Step 5. Your own one-page plan

Write on paper first. Ten minutes.

| Part | Your answer |
|---|---|
| Decision, and who makes it | |
| Research question | |
| Dataset, source and licence | |
| What could leak? | |
| Baseline used today | |
| Two candidate models, and why | |
| Measure, and why | |
| Largest commercial risk | |
| Largest ethical risk | |

Then make a copy of [`01_capstone_template.ipynb`](notebooks/01_capstone_template.ipynb), run it once as it is, and fill in phase 1.

**Expected output:** the template runs without changes. Its example reaches a test ROC-AUC of about 0.76.

### Step 6. Pitch and feedback

Each person has two minutes: the decision, the data, the baseline, the biggest risk. The others fill in the [peer feedback form](../capstone-projects/project-guidelines.md#peer-feedback-form). Say one strength before one problem.

**Checkpoint E.** Write down the one change that you will make because of the feedback.

### Step 7. One examination question

Eight minutes, on paper, without notes:

> A microfinance company in Nepal has 12,000 past loans. Six in a hundred were not repaid. The company must give a reason for every refusal. Recommend an approach, a measure and one risk. *(8 marks)*

Then exchange papers and mark them.

| Marks | For |
|---:|---|
| 1 | Classification, with a rare class |
| 2 | An interpretable first model, with a reason from the scenario |
| 1 | A stronger alternative, and its cost |
| 2 | Recall, precision or average precision and a threshold from costs, not accuracy |
| 2 | One risk that belongs to this scenario, such as people who were refused in the past and are missing from the data |

## Wrap-up questions

1. Which week's method will your project use, and which one did you reject?
2. What would make you say "machine learning is not needed here"?
3. Which three topics will you revise first?

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'dmml'` | Run the first cell of the notebook again |
| `streamlit: command not found` | Switch the environment on, or use `python -m streamlit run week-12/app/app.py` |
| `File does not exist: week-12/app/app.py` | Go to the top folder of the repository first |
| Your copy of the template fails after you change the dataset | Check `TARGET` and `NOT_ALLOWED`, then the column names in the two charts and in `GROUP` |
| The money table looks strange | Set `CALL_COST` and `SAVE_RATE` back to 60 and 0.25, then run all cells |

## After the workshop

- Correct your plan and show it to your tutor.
- Follow the [timeline in the assessment guide](../docs/assessment-guide.md#a1-a-timeline-that-works).
- Do the [practice paper](../resources/practice-questions.md#practice-paper) in two hours, by hand.
