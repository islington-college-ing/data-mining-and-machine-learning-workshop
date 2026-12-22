# Week 10 workshop guide

**Two hours in the lab.** Work in pairs. One person types and the other checks, then swap at each checkpoint. Bring paper and a calculator for Steps 1 and 5.

## Before you start

- Read sections 5.2 to 5.5 of the [lecture notes](lecture-notes.md).
- Run the setup cell and the first data cell of notebook 2 **before class**. It downloads Fashion-MNIST (about 30 MB) once.
- No GPU is needed. In Colab, a GPU makes notebook 2 faster: choose Runtime, then Change runtime type.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | Convolution and pooling on paper (Step 1) | Notebook 1, sections 3-5 |
| 0:20 | Check against Keras, learn a filter, vanishing gradients (Step 2) | Notebook 1, sections 6-7 |
| 0:35 | Train and open a CNN (Step 3) | Notebook 2, sections 4-6 |
| 0:55 | Overfitting, learning rates and the contest (Step 4) | Notebook 2, sections 7-9 |
| 1:15 | Short break | |
| 1:20 | RNN by hand and forecasting (Step 5) | Notebook 3, sections 4-7A |
| 1:40 | Sentiment analysis (Step 6) | Notebook 3, sections 7B-9 |
| 1:50 | Wrap-up questions | Below |

## Steps

### Step 1. Convolution on paper

Open [`01_convolution_from_scratch.ipynb`](notebooks/01_convolution_from_scratch.ipynb). Copy the 4 by 4 input and the 2 by 2 filter of section 5. Calculate all nine outputs, then the max pooling. Only then run the cells.

**Expected output:** the convolution is `[[2, 3, 0], [5, 5, 2], [0, 4, 7]]` and the max pooling is `[[3, 1], [2, 4]]`.

**Checkpoint A.** Without code, give the output size and the parameters of `Conv2D(6, 5)` on a 28 by 28 grey picture. (The table in section 5 has the answer: 24 and 156.)

### Step 2. Your code against Keras

Run sections 6 and 7.

**Expected output:** differences smaller than 0.000001. The learned filter looks like the designed one. In the sigmoid network, slopes in layer 9 are tens of thousands of times larger than in layer 2.

**Checkpoint B.** Explain to your partner why the early layers of the sigmoid network hardly learn.

### Step 3. A CNN

Open [`02_cnn_image_classification.ipynb`](notebooks/02_cnn_image_classification.ipynb). Before you run `build_cnn`, cover the last column of the size table and calculate it yourself.

**Expected output:** 56,714 parameters, and validation accuracy of about 0.86.

### Step 4. Experiments and the contest

Run section 7. It takes about a minute. While it runs, write down which model you expect to win and by how much.

| Model | My guess | Accuracy | Fit time (s) | Accuracy after a 2-pixel shift |
|---|---:|---:|---:|---:|
| Logistic regression | | | | |
| Random forest | | | | |
| SVM | | | | |
| CNN | | | | |
| My own CNN (section 8), validation accuracy | | | | not tested |

**Checkpoint C.** The standard error is about 0.007. Is the CNN clearly better than the SVM on centred pictures? And on moved pictures?

### Step 5. An RNN by hand, then forecasting

Open [`03_rnn_sequences.ipynb`](notebooks/03_rnn_sequences.ipynb). Calculate $h_1$, $h_2$ and $h_3$ with a calculator before running section 5. Then run sections 6 and 7A.

**Expected output:** hidden states 0.4621, 0.8786 and 0.6062. The LSTM on relative values and the linear regression both have a mean absolute error of about 4.4 to 4.5.

**Checkpoint D.** Why is the same LSTM so much worse on raw values?

### Step 6. Sentiment

Run Experiment B and section 9. Add two sentences of your own to the list in section 9 and try to fool both models.

**Expected output:** both models reach about 0.76 to 0.77 on test sentences.

## Wrap-up questions

1. In which of the three contests did deep learning clearly win? What was special there?
2. What would you say to a manager who wants "an AI with deep learning" for a table of 5,000 customers?
3. Which result this week would you want to see repeated on real data from Nepal before you trust it?

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not download fashion-...` | Check your internet connection, or save the file by hand in the folder shown in the message |
| `expected min_ndim=4, found ndim=3` | Add the channel dimension: `X[..., None]` |
| Loss stays at 2.30 | The network is guessing. Lower the learning rate. |
| Training is very slow | Close other programs, use fewer epochs, or use Colab with a GPU |
| `ResourceExhaustedError` or the kernel dies | Use a smaller batch size or fewer pictures |
| Your results differ by a point or so | Normal. GPUs and library versions round differently. |
| The LSTM forecast is a flat line | Check the scaling, and that the input has the shape (windows, 24, 1) |

## Before next week

- Finish the beginner and intermediate [exercises](exercises/exercises.md).
- Think of one problem at your workplace or college where a pre-trained model could help. [Week 11](../week-11/README.md) starts with transfer learning.
