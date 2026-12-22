# Week 10: Advanced deep learning

[Course home](../README.md) · Previous: [Week 9](../week-09/README.md) · Next: [Week 11](../week-11/README.md)

**In one line:** networks built for pictures (CNNs) and for sequences (RNNs and LSTMs), how to stop them from overfitting, and when a classical model is just as good.

**Learning Outcomes:** LO3, LO4, LO5, LO6

## Do it in this order

| Step | What | Time |
|---:|---|---:|
| 1 | Read the [lecture notes](lecture-notes.md) | 90 min |
| 2 | Follow the [workshop guide](workshop-guide.md) with the notebooks below | 2 h |
| 3 | Try the [exercises](exercises/exercises.md) | 2 h |
| 4 | Check the [solutions](solutions/solutions.ipynb) | 30 min |

## Notebooks

**In class:** the lecturer uses the [Week 10 lab slides](../slides/week-10-lab-advanced-deep-learning.pptx), with each step to follow.

| Notebook | What you do | Open in Colab |
|---|---|---|
| [1. Convolution from scratch](notebooks/01_convolution_from_scratch.ipynb) | Slide filters over a real photo, check your code against Keras, and measure vanishing gradients | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-10/notebooks/01_convolution_from_scratch.ipynb) |
| [2. Classifying clothes with a CNN](notebooks/02_cnn_image_classification.ipynb) | Compare a CNN with classical models, look at its filters, and test dropout and learning rates | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-10/notebooks/02_cnn_image_classification.ipynb) |
| [3. Recurrent networks for sequences](notebooks/03_rnn_sequences.ipynb) | Work through an RNN step by hand, forecast demand, and classify the sentiment of reviews | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-10/notebooks/03_rnn_sequences.ipynb) |

## Topics covered

Deep networks · convolution, filters and kernels · stride and padding · pooling · flattening · fully connected layers · counting parameters · recurrent neural networks · sequence modelling · LSTM · vanishing gradients · dropout, L2, early stopping and data augmentation · learning-rate tuning and schedules · CIFAR-10 · sentiment analysis · CNN against classical machine learning

## Datasets

Fashion-MNIST (real, about 30 MB downloaded once), `movie_sentences` (real, a small download), and a synthetic electricity-demand series made in notebook 3. CIFAR-10 (real) is optional and is not run by default. See the [dataset catalogue](../docs/dataset-catalog.md).

## Interactive lab

Open the [interactive labs](../interactive-labs/README.md) to experiment with networks and other models in the browser.

## Before you start

You need forward propagation, backpropagation and Keras from [Week 4](../week-04/README.md), and train, validation and test splits from [Week 8](../week-08/README.md).
