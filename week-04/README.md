# Week 4: Neural network fundamentals

[Course home](../README.md) · Previous: [Week 3](../week-03/README.md) · Next: [Week 5](../week-05/README.md)

**In one line:** how a neural network computes an answer, how it learns from its mistakes, and when it is worth using instead of logistic regression.

**Learning Outcomes:** LO3, LO4, LO5, LO6

## Do it in this order

| Step | What | Time |
|---:|---|---:|
| 1 | Read the [lecture notes](lecture-notes.md) | 80 min |
| 2 | Follow the [workshop guide](workshop-guide.md) with the notebooks below | 2 h |
| 3 | Try the [exercises](exercises/exercises.md) | 2 h |
| 4 | Check the [solutions](solutions/solutions.ipynb) | 30 min |

## Notebooks

**In class:** the lecturer uses the [Week 4 lab slides](../slides/week-04-lab-neural-network-fundamentals.pptx), with each step to follow.

| Notebook | What you do | Open in Colab |
|---|---|---|
| [1. Perceptron and network from scratch](notebooks/01_perceptron_and_mlp_from_scratch.ipynb) | Solve AND, fail at XOR, work through backpropagation by hand, and test networks on customer churn | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-04/notebooks/01_perceptron_and_mlp_from_scratch.ipynb) |
| [2. Digits with Keras](notebooks/02_mnist_with_keras.ipynb) | Read handwritten digits, compare with logistic regression, and study layers, neurons, activations and optimizers | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-04/notebooks/02_mnist_with_keras.ipynb) |

## Topics covered

Artificial neuron · perceptron · multilayer perceptron · input, hidden and output layers · weights and biases · activation functions · forward propagation · cross-entropy loss · backpropagation and the chain rule · optimizers (SGD, momentum, Adam) · introduction to deep learning · neural network against logistic regression

## Datasets

MNIST digits (real, 5,000 images, no download), `telco_churn` (fictional sample from IBM), and in the exercises `nepal_loans` and `hotel_bookings` (both synthetic). See the [dataset catalogue](../docs/dataset-catalog.md).

## Interactive lab

Open the [interactive labs](../interactive-labs/README.md) and look for the neural network lab, where you can change the layers and watch the boundary move.

## Before you start

You need logistic regression, cross-entropy and gradient descent from [Week 3](../week-03/README.md).
