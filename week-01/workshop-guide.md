# Week 1 workshop guide

**Two hours in the lab.** Work in pairs. One person types and the other checks, then swap at each checkpoint.

## Before you start

- Finish the [setup guide](../docs/setup-guide.md), or open the notebooks in Google Colab from the [Week 1 page](README.md).
- No dataset download is needed this week.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | Check your environment (Step 1) | Notebook 1 |
| 0:15 | First look at real data (Step 2) | Notebook 1, sections 3-5 |
| 0:40 | Student data: distributions and relationships (Step 3) | Notebook 1, sections 6-8 |
| 1:00 | Short break and discussion of section 9 | |
| 1:10 | First models and overfitting (Step 4) | Notebook 2, sections 3-7 |
| 1:40 | First neural network, change the settings (Step 5) | Notebook 2, section 8 |
| 1:50 | Wrap-up questions | Below |

## Steps

### Step 1. Check your environment

Open [`01_introduction_and_eda.ipynb`](notebooks/01_introduction_and_eda.ipynb) and run the first cell.

**Expected output:** `Workshop code found.`

### Step 2. First look at real data

Run sections 3 to 5 one cell at a time. **Before** each chart appears, write down what you expect to see.

**Checkpoint A.** Can you say what one row of the electricity table represents?

### Step 3. Explore the student data

Run sections 6 to 8. In section 8, try three different features.

**Checkpoint B.** Which feature separates students who drop out from those who stay most clearly? Show your evidence to another pair.

### Step 4. First models

Open [`02_first_models.ipynb`](notebooks/02_first_models.ipynb) and run sections 3 to 7.

**Checkpoint C.** Point to the overfitting region on the chart and explain it aloud without using the word "overfitting".

### Step 5. Change the network

In section 8, change `UNITS` to 1, then 64. Change `LEARNING_RATE` to 0.5. Record what happens to validation accuracy each time.

| Units | Learning rate | Validation accuracy | What the curves look like |
|---:|---:|---:|---|
| 8 | 0.01 | | |
| 1 | 0.01 | | |
| 64 | 0.01 | | |
| 8 | 0.5 | | |

## Wrap-up questions

1. What surprised you in the data?
2. Which model would you show to the college principal, and why?
3. What would you want to know about the data before trusting any of this?

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'dmml'` | Run the setup cell at the top of the notebook first |
| `StopIteration` in the setup cell | You opened the notebook outside the repository. Clone the whole repository, or use Colab. |
| TensorFlow prints warnings about CPU instructions | These are harmless |
| A chart does not appear | Run the cell again, and check that the import cell ran without errors |
| `ValueError: Input X contains NaN` | A column has missing values. This is part of the challenge, and Week 2 covers it properly. |

## Before next week

- Finish the beginner and intermediate [exercises](exercises/exercises.md).
- Read Géron (2019), chapter 2.
