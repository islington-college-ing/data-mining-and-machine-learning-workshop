# Week 4 workshop guide

**Two hours in the lab.** Work in pairs. One person types and the other checks, then swap at each checkpoint. Bring paper and a calculator for Step 2.

## Before you start

- Read sections 5 and 6 of the [lecture notes](lecture-notes.md).
- The churn table (under 1 MB) is downloaded once, the first time you use it. The digits need no download.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | One neuron: AND, OR and XOR (Step 1) | Notebook 1, sections 3-4 |
| 0:15 | Forward and backward pass on paper (Step 2) | Notebook 1, section 5 |
| 0:40 | Network from scratch and the gradient check (Step 3) | Notebook 1, section 6 |
| 0:55 | Boundaries and churn (Step 4) | Notebook 1, section 7 |
| 1:10 | Short break | |
| 1:15 | Digits with Keras (Step 5) | Notebook 2, sections 3-6 |
| 1:30 | Experiments (Step 6) | Notebook 2, sections 7-8 |
| 1:45 | Study the mistakes, then wrap up (Step 7) | Notebook 2, section 9 |

## Steps

### Step 1. One neuron

Open [`01_perceptron_and_mlp_from_scratch.ipynb`](notebooks/01_perceptron_and_mlp_from_scratch.ipynb). Run the setup cell and sections 3 and 4. **Before** the plot appears, try to draw one line on paper that separates the XOR points.

**Expected output:** mistakes fall to 0 for AND and OR. For XOR they stay at 3 or 4 in every epoch.

**Checkpoint A.** Explain to your partner why more epochs cannot help with XOR.

### Step 2. One forward and one backward pass, on paper

Copy the small network of section 5 onto paper. Calculate $z_1$, $z_2$, $h_1$, $h_2$, $p$ and the loss. Then calculate the slopes. Only then run the cell.

**Expected output:** `p = 0.7311, loss = 1.3133`, and after one step `p = 0.4936, loss = 0.6804`.

**Checkpoint B.** Point to one weight in the picture. Name the two numbers that were multiplied to give its slope.

### Step 3. The network and the gradient check

Run section 6. Find the lines for "forward", "backward" and "update" in `train_network`.

**Expected output:** XOR probabilities near 0, 1, 1, 0. The gradient check shows differences far below 0.000001.

### Step 4. Experiments A and B

Run section 7. Predict first: which of the nine boundaries will be straight? Which model will win on churn?

**Checkpoint C.** The large network has the best training score. Why would you still not use it?

### Step 5. Digits with Keras

Open [`02_mnist_with_keras.ipynb`](notebooks/02_mnist_with_keras.ipynb) and run sections 3 to 6. Check the number of parameters by hand before you look at `network.summary()`.

**Expected output:** `Total params: 101,770`. Validation accuracy is about 0.88 for logistic regression and about 0.92 for the network.

### Step 6. Your own experiments

Run section 7, then use the cell in section 8. Change **one** setting at a time and record every run, including the bad ones.

| Hidden layers | Activation | Optimizer | Rate | Epochs | Parameters | Training accuracy | Validation accuracy | What I learned |
|---|---|---|---:|---:|---:|---:|---:|---|
| (128,) | relu | adam | 0.001 | 15 | 101,770 | | | Standard |
| (64, 32) | relu | adam | 0.003 | 10 | | | | |
| | | | | | | | | |
| | | | | | | | | |
| | | | | | | | | |

**Checkpoint D.** Is your best network really better than the standard one? Use the standard error of about 0.01 in your answer.

### Step 7. Study the mistakes

Run section 9. Choose two images from the gallery. For each, decide whether a person would also be unsure.

## Wrap-up questions

1. When did the network win, when did it not, and what is the difference between the two problems?
2. Which single setting changed the result most?
3. A manager asks why customer 1024 was marked as likely to leave. What could you say with each model?

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'dmml'` | Run the setup cell at the top of the notebook first |
| `Could not download telco_churn.csv` | Check your internet connection, or save the file by hand in the folder shown in the message |
| Loss is `nan` | The learning rate is too high. Divide it by 10. |
| Accuracy stays near 10% on digits | Check that the pixels were divided by 255 and that the output layer uses softmax |
| `Shapes (None, 1) and (None, 10) are incompatible` | Use `sparse_categorical_crossentropy` when the labels are single numbers |
| Your numbers differ in the third decimal | Normal. Library versions and processors round differently. |
| Section 7 of notebook 2 is slow | Reduce `epochs=15` to 8, or close other programs |

## Before next week

- Finish the beginner and intermediate [exercises](exercises/exercises.md).
- Read Géron (2019), chapter 6, on decision trees. [Week 5](../week-05/README.md) starts there.
