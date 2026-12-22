# Week 4 lecture notes: Neural network fundamentals

[Week 4 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Case study](#13-real-world-case-study-reading-digits-on-paper-forms) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Describe an artificial neuron and the perceptron, and explain why a perceptron cannot learn XOR. (LO3)
- Name the parts of a multilayer perceptron and count its parameters. (LO3)
- Choose suitable activation and loss functions for a task. (LO3)
- Work through one forward pass and one backward pass by hand. (LO5)
- Compare the optimizers SGD, momentum and Adam. (LO5)
- Compare a neural network with logistic regression on images and on a business table, and judge which one to use. (LO4, LO6)

## 2. Introduction

Last week you met logistic regression. It multiplies each feature by a weight, adds everything up, and turns the total into a probability. That is already one artificial neuron.

A **neural network** connects many such neurons in layers. The output of one layer becomes the input of the next. This lets the network build its own features, instead of using only the columns you give it.

The price is that a network has many more weights, more settings to choose, and no simple explanation for its answers. This week you will open the box, see how it learns, and test when the price is worth paying.

## 3. Why the topic matters

- **It is the base of modern AI.** Image recognition, speech recognition and large language models are all neural networks trained with the backpropagation method in these notes.
- **Tools hide it.** Keras trains a network with one line. When the loss does not fall, you need to know what is happening inside.
- **It is often used where it is not needed.** On many ordinary business tables a simpler model is just as good. A professional must be able to show this with evidence.

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Neuron** (unit) | Adds up weighted inputs and applies a function | One logistic regression |
| **Weight** | How strongly one input counts, and in which direction | 0.5 for income |
| **Bias** | A number added to the total. It moves the decision point. | A starting score |
| **Input layer** | The features themselves. It does no calculation. | 784 pixels |
| **Hidden layer** | Neurons between the input and the output | 128 neurons |
| **Output layer** | Neurons that give the final answer | 10 digit probabilities |
| **Activation function** | A curve applied to the total, so that the network is not just a straight line | ReLU |
| **Forward propagation** | Computing the output from the input, layer by layer | A prediction |
| **Loss** | A number that says how wrong the output is | Cross-entropy |
| **Backpropagation** | Working out how each weight changed the loss, from the last layer back to the first | The gradients |
| **Gradient** | The list of slopes of the loss, one for each weight | |
| **Optimizer** | The rule that uses the gradient to change the weights | Adam |
| **Learning rate** | The size of each step | 0.001 |
| **Batch** | The group of rows used for one update | 64 images |
| **Epoch** | One full pass through the training data | 15 epochs |

## 5. Theoretical explanation

### 5.1 The artificial neuron

**Plain language.** A neuron takes several numbers, multiplies each by a weight, adds a bias, and passes the total through an activation function.

**Analogy.** A bank officer gives points for a good salary, takes points away for late payments, starts from a base score, and then decides. The points are the weights and the base score is the bias.

The name comes from biology, but the similarity is loose. Real brain cells are far more complex. Treat a neural network as mathematics, not as a model of the brain.

### 5.2 The perceptron

Rosenblatt (1958) described the **perceptron**: a single neuron with a hard yes-or-no output. It learns only from mistakes. If it says 0 and the answer is 1, it moves its weights towards that row. If it says 1 and the answer is 0, it moves them away.

A neuron with two inputs draws one straight line. So the perceptron works only when a straight line can separate the classes. We then call the classes **linearly separable**.

![Three plots of logic problems. A straight line separates the classes for AND and OR but not for XOR](visualizations/perceptron_logic.png)

*From [notebook 1](notebooks/01_perceptron_and_mlp_from_scratch.ipynb). AND and OR are solved. For XOR, no line gives more than 3 of 4 correct, and the perceptron never settles.*

### 5.3 The multilayer perceptron

A **multilayer perceptron (MLP)** puts one or more hidden layers between input and output. Every neuron in one layer is connected to every neuron in the next, so these layers are called **fully connected** or **dense**.

```mermaid
flowchart LR
    subgraph I["Input layer"]
        x1["x1"]
        x2["x2"]
    end
    subgraph H["Hidden layer: builds new features"]
        h1["h1"]
        h2["h2"]
        h3["h3"]
    end
    subgraph O["Output layer"]
        p["p"]
    end
    x1 --> h1 & h2 & h3
    x2 --> h1 & h2 & h3
    h1 & h2 & h3 --> p
```

**How it solves XOR.** XOR means "at least one, but not both". One hidden neuron can learn "at least one" (OR). Another can learn "both" (AND). The output neuron then says "OR and not AND". Each step is a straight line, but together they do what one line cannot.

**Analogy.** In a company, field staff notice simple facts, team leaders combine them into a report, and the director decides from the reports. Nobody sees everything, but the organization can answer questions that no single person could.

### 5.4 Activation functions

Without an activation function, a stack of layers collapses into one straight-line model. The activation is what makes extra layers useful.

![Outputs and slopes of sigmoid, tanh and ReLU](visualizations/activation_functions.png)

*The dashed line is the slope, which is what learning depends on.*

| Function | Formula | Output range | Typical use | Weak point |
|---|---|---|---|---|
| **Sigmoid** | $\frac{1}{1+e^{-z}}$ | 0 to 1 | Output layer for yes or no | Slope is at most 0.25, and near 0 at both ends |
| **Tanh** | $\frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}$ | -1 to 1 | Hidden layers of small or recurrent networks | Slope is near 0 at both ends |
| **ReLU** (rectified linear unit) | $\max(0, z)$ | 0 and above | Hidden layers, the usual first choice | A neuron that always gets a negative total stops learning ("dead ReLU") |
| **Softmax** | $\frac{e^{z_k}}{\sum_j e^{z_j}}$ | 0 to 1, adds up to 1 | Output layer for several classes | Probabilities can be over-confident |
| **Linear** (none) | $z$ | Any number | Output layer for regression | Useless in hidden layers |

### 5.5 How a network learns

```mermaid
flowchart LR
    A["Batch of rows"] --> B["Forward pass:<br/>compute predictions"]
    B --> C["Compute the loss"]
    C --> D["Backward pass:<br/>one slope per weight"]
    D --> E["Optimizer changes<br/>every weight a little"]
    E -->|next batch| A
```

**Analogy for backpropagation.** A restaurant serves a dish that is too salty. The manager asks the chef, the chef asks the assistants, and each person works out how much their own step added to the problem. The blame flows backwards, in proportion to each person's influence. Everyone then adjusts slightly, and the next dish is a little better.

Rumelhart, Hinton and Williams (1986) made this method widely known. They showed that hidden neurons trained in this way come to represent useful features of the task.

### 5.6 Optimizers

All three optimizers below use the same slopes. They differ in how they use them.

| Optimizer | Idea | Strength | Weakness |
|---|---|---|---|
| **SGD** (stochastic gradient descent) | Step straight down the slope of one batch | Simple, few settings | Slow, sensitive to the learning rate |
| **Momentum** | Add up earlier steps, like a ball rolling downhill | Faster in a steady direction | Can roll past the lowest point |
| **Adam** (adaptive moment estimation) | Momentum, plus a separate step size for each weight | Works well with its default settings | Uses more memory. Not always the best on new data. |

"Stochastic" means random: each batch is a random sample, so each step is slightly noisy.

![Training loss over 60 epochs for SGD, momentum and Adam](visualizations/optimizers.png)

*The same network, data and learning rate. Plain SGD would do better with a larger learning rate, so this is not a verdict that SGD is bad.*

### 5.7 An introduction to deep learning

**Deep learning** means neural networks with several hidden layers. LeCun, Bengio and Hinton (2015) describe it as learning representations at several levels: in a picture, for example, edges first, then parts, then objects.

| Use deep learning when | Prefer a simpler model when |
|---|---|
| The input is images, sound or text | The input is an ordinary table |
| There are many thousands of examples, or a pre-trained network to start from | There are hundreds or a few thousand rows |
| Small gains in accuracy are worth real money | A reason must be given for each decision |
| You have the skills and computers to train and maintain it | The model must run cheaply or be checked by an auditor |

Week 10 covers the deep architectures for images and sequences, and Week 11 covers pre-trained networks.

## 6. Mathematical foundations

### 6.1 One neuron

$$z = \sum_{j=1}^{m} w_j x_j + b \qquad a = g(z)$$

- $x_j$ is input number $j$, and $m$ is the number of inputs.
- $w_j$ is the weight for that input.
- $b$ is the bias.
- $z$ is the weighted total.
- $g$ is the activation function, and $a$ is the output of the neuron.

### 6.2 A whole layer at once

$$\mathbf{z}^{(l)} = W^{(l)} \mathbf{a}^{(l-1)} + \mathbf{b}^{(l)} \qquad \mathbf{a}^{(l)} = g\big(\mathbf{z}^{(l)}\big)$$

- $l$ is the number of the layer. $\mathbf{a}^{(0)}$ is the input $\mathbf{x}$.
- $W^{(l)}$ is the table (matrix) of weights, with one row for each neuron in layer $l$.
- $\mathbf{b}^{(l)}$ is the list (vector) of biases.

Doing this for each layer in turn is **forward propagation**.

*Code note.* Programs usually store one observation per **row**, so they write `X @ W + b` and the weight table is turned on its side.

### 6.3 The loss

For a class label we use **cross-entropy**. With $K$ classes and $n$ observations:

$$L = -\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{K} y_{ik} \ln p_{ik}$$

- $y_{ik}$ is 1 if observation $i$ belongs to class $k$, and 0 otherwise.
- $p_{ik}$ is the predicted probability of class $k$ for observation $i$.

Only the true class survives in the inner sum. So the loss for one row is simply $-\ln(\text{probability given to the true class})$. For two classes this is the same loss as in Week 3.

### 6.4 Backpropagation: the chain rule, organized

The **chain rule** says that if $L$ depends on $z$, and $z$ depends on $w$, then:

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \times \frac{\partial z}{\partial w}$$

The symbol $\partial$ means "a small change in". Define the **error signal** of a layer as $\boldsymbol{\delta}^{(l)} = \partial L / \partial \mathbf{z}^{(l)}$. Backpropagation then needs only three rules.

**Rule 1, at the output** (softmax or sigmoid with cross-entropy):

$$\boldsymbol{\delta}^{(\text{out})} = \mathbf{p} - \mathbf{y}$$

*Why is it so simple?* For one sigmoid output, $\partial L/\partial p = (p-y)/(p(1-p))$ and $\partial p/\partial z = p(1-p)$. Multiply them, and $p(1-p)$ cancels.

**Rule 2, one layer back:**

$$\boldsymbol{\delta}^{(l)} = \big(W^{(l+1)}\big)^{\top} \boldsymbol{\delta}^{(l+1)} \odot g'\big(\mathbf{z}^{(l)}\big)$$

- $\top$ means the matrix is turned on its side (transposed), because the signal travels backwards.
- $\odot$ means multiply element by element.
- $g'$ is the slope of the activation function.

**Rule 3, the slopes for the weights and biases:**

$$\frac{\partial L}{\partial W^{(l)}} = \boldsymbol{\delta}^{(l)} \big(\mathbf{a}^{(l-1)}\big)^{\top} \qquad \frac{\partial L}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)}$$

In words: the slope of a weight is *the error signal of the neuron it feeds* times *the value it carried*. A weight whose input was 0 gets a slope of 0, because it had no influence.

**Why it matters that this is efficient.** The simple alternative is to nudge every weight and compute the loss again. That needs two forward passes for each weight. For 101,770 weights that means more than 200,000 forward passes for a single step. Backpropagation gets all the slopes from one forward and one backward pass.

**A warning hidden in rule 2.** Every layer multiplies by $g'$. With sigmoid, $g'$ is at most 0.25, so after five layers the signal can be multiplied by at most $0.25^5 \approx 0.001$, apart from the effect of the weights. Early layers then learn very slowly. This is the **vanishing gradient** problem, and Week 10 measures it.

### 6.5 The optimizers

With slope $g_t$ at step $t$ and learning rate $\eta$ (eta):

$$\text{SGD:}\quad w \leftarrow w - \eta\, g_t$$

$$\text{Momentum:}\quad m_t = \beta m_{t-1} + g_t, \qquad w \leftarrow w - \eta\, m_t$$

$$\text{Adam:}\quad m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

$$w \leftarrow w - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}, \qquad \hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$

- $m_t$ is a running memory of the slopes. $v_t$ is a running average of the squared slopes.
- $\beta$, $\beta_1$ and $\beta_2$ say how long the memory lasts. Usual values are 0.9, 0.9 and 0.999.
- The hats correct for the fact that both averages start at zero.
- $\epsilon$ is a tiny number that prevents division by zero.

Kingma and Ba (2015) introduced Adam. A weight with large slopes gets divided by a large number, so its steps stay moderate.

## 7. Important formulas

| Formula | Symbols | What it calculates, and when to use it | Example and how to read it |
|---|---|---|---|
| $z = \mathbf{w}\cdot\mathbf{x} + b$ | $\mathbf{w}$ weights, $\mathbf{x}$ inputs, $b$ bias | The total inside a neuron. In every layer. | $0.4(2) - 0.2(3) + 0.1 = 0.3$. Slightly positive, so the neuron leans towards "yes". |
| $\sigma(z) = \frac{1}{1+e^{-z}}$ | $z$ total, $e \approx 2.718$ | A probability. Output layer for two classes. | $\sigma(0.3) = 0.574$. A 57% chance of class 1. |
| $p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$ | $z_k$ score of class $k$ | Probabilities for several classes. | Scores 2, 1, 0.1 give 0.659, 0.242, 0.099. They add up to 1. |
| $L = -\ln p_c$ | $p_c$ probability of the true class | The loss for one row. Classification. | $-\ln 0.659 = 0.417$. A perfect answer gives 0. |
| $w \leftarrow w + \eta(y-\hat{y})x$ | $\eta$ learning rate, $y$ truth, $\hat{y}$ answer | The perceptron update. | If $y = \hat{y}$ nothing changes. |
| $\delta = p - y$ | $p$ prediction, $y$ truth | The error signal at the output. | $0.73 - 0 = 0.73$. Too high, so the total must come down. |
| $\text{parameters} = m k + k$ | $m$ inputs, $k$ neurons | Weights and biases in one dense layer. Use it to judge model size against data size. | $784 \times 128 + 128 = 100{,}480$ |
| $\frac{\partial L}{\partial w} \approx \frac{L(w+\epsilon)-L(w-\epsilon)}{2\epsilon}$ | $\epsilon$ a tiny nudge | A slope by experiment. Use it to test your backpropagation code. | 1.4621 both ways in Example 2. Equal, so the code is right. |

## 8. Step-by-step numerical examples

### Example 1: the perceptron learns AND

Start with $w_1 = w_2 = b = 0$ and learning rate 1. The neuron says 1 when $z \ge 0$. Here is the first epoch.

| Row | $z$ | Says | Truth | Change |
|---|---:|---:|---:|---|
| (0, 0) | 0 | 1 | 0 | $b = -1$ |
| (0, 1) | -1 | 0 | 0 | none |
| (1, 0) | -1 | 0 | 0 | none |
| (1, 1) | -1 | 0 | 1 | $w_1 = 1$, $w_2 = 1$, $b = 0$ |

There were two mistakes. The notebook shows that learning stops in epoch 6 with $w_1 = 2$, $w_2 = 1$ and $b = -3$.

**Check.** (1, 1) gives $2 + 1 - 3 = 0$, so 1. (1, 0) gives $2 - 3 = -1$, so 0. (0, 1) gives $1 - 3 = -2$, so 0. (0, 0) gives $-3$, so 0. All correct.

**Interpretation.** The solution depends on the order of the rows, and many other lines would work equally well.

### Example 2: one full forward and backward pass

A network has two inputs, two hidden ReLU neurons and one sigmoid output. The input is $x = (1, 2)$ and the truth is $y = 0$.

**Step 1. Forward to the hidden layer.**

- $z_1 = 0.5(1) + 0.25(2) + 0 = 1.0$, so $h_1 = \max(0, 1.0) = 1.0$
- $z_2 = -0.5(1) + 0.5(2) + 0 = 0.5$, so $h_2 = \max(0, 0.5) = 0.5$

**Step 2. Forward to the output.** The output weights are $1$ and $-1$ and the bias is $0.5$.

- $z_o = 1(1.0) - 1(0.5) + 0.5 = 1.0$
- $p = \sigma(1.0) = 0.7311$

**Step 3. Loss.** $L = -\ln(1 - 0.7311) = 1.3133$

**Step 4. Error signal at the output.** $\delta_o = p - y = 0.7311$

**Step 5. Slopes of the output weights.** Multiply $\delta_o$ by the value each weight carried.

- first weight: $0.7311 \times 1.0 = 0.7311$
- second weight: $0.7311 \times 0.5 = 0.3655$
- bias: $0.7311$

**Step 6. Error signals of the hidden layer.** The slope of ReLU is 1 for both, because both totals are positive.

- $\delta_1 = 0.7311 \times 1 \times 1 = 0.7311$
- $\delta_2 = 0.7311 \times (-1) \times 1 = -0.7311$

**Step 7. Slopes of the hidden weights.** Multiply each $\delta$ by the input.

| | from $x_1 = 1$ | from $x_2 = 2$ | bias |
|---|---:|---:|---:|
| Hidden neuron 1 | 0.7311 | 1.4621 | 0.7311 |
| Hidden neuron 2 | -0.7311 | -1.4621 | -0.7311 |

**Step 8. Update with learning rate 0.1.** For example, $0.25 - 0.1(1.4621) = 0.1038$. Change all nine parameters and run forward again: $p$ falls from 0.7311 to 0.4936, and the loss falls from 1.3133 to 0.6804.

![The small network with its weights in blue and its slopes in orange](visualizations/forward_backward.png)

**Interpretation.** The prediction was too high. Weights with a positive slope went down and weights with a negative slope went up, all by an amount in proportion to their influence. The numerical gradient check in the notebook gives the same slopes to six decimals.

### Example 3: counting parameters

A digit network has 784 inputs, 128 hidden neurons and 10 outputs.

- Hidden layer: $784 \times 128 + 128 = 100{,}480$
- Output layer: $128 \times 10 + 10 = 1{,}290$
- Total: $101{,}770$

**Interpretation.** There are about 32 parameters for each of the 3,200 training images. The network can memorize them, and in the notebook it does: training accuracy reaches 100%.

## 9. Algorithm explanation

**Perceptron.** Start at zero. Go through the rows. After each mistake, move the weights by the learning rate times the input, towards the right answer. Stop when an epoch has no mistakes. If the classes are linearly separable, it always stops. If not, it never does, so set a maximum number of epochs.

**MLP with mini-batch training.**

1. Scale the features. Large inputs push neurons into the flat part of their activation.
2. Set the weights to small **random** values and the biases to zero.
3. Shuffle the rows and cut them into batches.
4. For each batch: forward pass, loss, backward pass, update.
5. After each epoch, measure the loss on validation data.
6. Stop after a set number of epochs, or when validation loss stops falling.

**Settings to choose:** layers, neurons, activation, optimizer, learning rate, batch size and epochs. Start with one hidden layer, ReLU and Adam at 0.001. Change the learning rate first, because it usually matters most.

**When to use it:** pixels, sound or text, many examples, and combinations of inputs that carry the meaning. **When not to:** small tables, or decisions that need a reason.

## 10. Algorithm pseudocode

```text
PERCEPTRON(X, y, learning rate r, max epochs E)
    w <- 0, b <- 0
    repeat up to E times
        mistakes <- 0
        for each row x with label t
            guess <- 1 if w·x + b >= 0, else 0
            w <- w + r * (t - guess) * x
            b <- b + r * (t - guess)
            if guess ≠ t: mistakes <- mistakes + 1
        if mistakes = 0: stop
    return w, b

TRAIN-MLP(X, y, layers 1..L, learning rate r, epochs E)
    W[l] <- small random numbers, b[l] <- 0, for every layer l
    repeat E times
        for each random batch (A, T)
            a[0] <- A
            for l = 1 to L                                  # forward
                z[l] <- W[l] a[l-1] + b[l]
                a[l] <- g(z[l])       (softmax for l = L)
            d[L] <- (a[L] - T) / batch size                 # backward
            for l = L-1 down to 1
                d[l] <- transpose(W[l+1]) d[l+1] * g'(z[l])
            for l = 1 to L                                  # update
                W[l] <- W[l] - r * d[l] transpose(a[l-1])
                b[l] <- b[l] - r * (sum of d[l] over the batch)
    return W, b
```

## 11. Python implementation

The whole of learning, for one hidden layer:

```python
import numpy as np


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])  # XOR
truth, rng = np.eye(2)[y], np.random.default_rng(0)
W1, b1 = rng.normal(0, 0.7, (2, 4)), np.zeros(4)
W2, b2 = rng.normal(0, 0.5, (4, 2)), np.zeros(2)

for step in range(2000):
    h = np.tanh(X @ W1 + b1)  # forward
    p = softmax(h @ W2 + b2)
    d2 = (p - truth) / len(X)  # backward
    d1 = (d2 @ W2.T) * (1 - h**2)
    W2 -= 0.5 * h.T @ d2  # update
    b2 -= 0.5 * d2.sum(axis=0)
    W1 -= 0.5 * X.T @ d1
    b1 -= 0.5 * d1.sum(axis=0)

print(p.argmax(axis=1))  # [0 1 1 0]
```

The same idea in Keras, for digits:

```python
model = keras.Sequential([
    keras.Input((784,)),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=15, batch_size=64)
```

`sparse_categorical_crossentropy` accepts labels such as 7. Use `categorical_crossentropy` if the labels are one-hot vectors. The class `dmml.scratch.MLP` is our own version with any number of layers.

## 12. Visual illustrations

![Nine decision boundaries for three activations and three hidden sizes](visualizations/hidden_size_activation.png)

*A toy dataset, made for drawing. With a linear activation (top row), more neurons still give a straight line. With ReLU and enough neurons, the boundary bends around the groups.*

![Training and validation loss and accuracy over 30 epochs](visualizations/mnist_learning_curves.png)

*From [notebook 2](notebooks/02_mnist_with_keras.ipynb). Training loss keeps falling, while validation loss is lowest around epoch 10 and then rises slightly. The network is starting to memorize.*

![Validation loss for four optimizer settings](visualizations/mnist_optimizers.png)

*A learning rate that is too small learns slowly (SGD, 0.01). One that is too large makes validation loss climb (Adam, 0.05).*

## 13. Real-world case study: reading digits on paper forms

| Step | Answer |
|---|---|
| **Problem** | An office receives paper forms with handwritten digits, and typing them in by hand is slow |
| **Why it matters** | A wrong digit in an account number or an amount costs money and trust |
| **Target** | Which digit (0 to 9), so this is classification with ten classes |
| **Data** | 5,000 genuine MNIST digits, equally common |
| **Baseline** | Guessing one digit every time: 10% |
| **Simple model** | Logistic regression: 90.9% on 1,000 test images |
| **Network** | One hidden layer of 128 neurons: 93.4%. It fixed 35 errors of the simple model and added 10 new ones. |
| **What it means for a form** | If errors were independent, an 8-digit number would be fully right only $0.934^8 \approx 58\%$ of the time. A good score per digit can be a poor score per form. |
| **A better design** | Accept only answers with at least 90% confidence. This covered 85% of images, with 98.2% accuracy. A person checks the rest. |
| **Limitations** | MNIST digits are clean, centred and written in one country. Forms in Nepal may use Devanagari numerals, other pens and poor scans. |
| **Ethical risk** | People with unusual or shaky handwriting, often older people, would suffer more errors and delays |
| **Commercial risk** | Some errors are made with high confidence. Add checks that do not depend on the model, such as check digits and totals. |
| **Deployment** | Test on real local forms, keep the images for audit, and track how often staff correct the model |

All figures are from [notebook 2](notebooks/02_mnist_with_keras.ipynb).

![Twelve test digits that the network read wrongly with high confidence](visualizations/mnist_mistakes.png)

*Wrong answers with the highest confidence. A high probability is not a guarantee.*

## 14. Dataset explanation

| Dataset | Kind | Rows | Used for |
|---|---|---:|---|
| MNIST, small version | **Real** | 5,000 images | Digits: network against logistic regression |
| `telco_churn` | **Fictional sample** (IBM) | 7,043 | The same comparison on a business table |
| `nepal_loans` | **Synthetic** | 4,000 | Notebook challenge |
| `hotel_bookings` | **Synthetic** | 3,000 | Exercise I3 |
| Two moons, AND, OR, XOR | **Toy**, generated | 4 to 400 | Drawing decision boundaries |

MNIST comes from LeCun and others (1998). Sources and licences are in the [dataset catalogue](../docs/dataset-catalog.md).

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md).

## 16. Expected learning outcomes

After the workshop you should have a perceptron and a small network that you understand line by line, a hand calculation that agrees with code, a table of Keras experiments, and a clear answer to the question "does this problem need a neural network?"

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| Not scaling the features | Large values saturate neurons, and training stalls | Standardize, with means learned from training rows only |
| All weights start at zero | All hidden neurons stay identical for ever | Use small random values (libraries do this) |
| No activation in hidden layers | The whole network is one straight-line model | Use ReLU |
| Sigmoid output with 10 classes and softmax loss | The output and the loss do not match | See the table in exercise B4 |
| Blaming the network when the loss jumps | The learning rate is probably too large | Divide it by 10 and try again |
| Declaring a winner from a difference of 0.5% | It is inside random error | Compare with the standard error, or repeat with several seeds |
| Not trying logistic regression first | You cannot show that the network was worth it | Always include a simple model |

## 18. Limitations

- **Data-hungry.** With few rows, a network easily memorizes them.
- **Many settings.** Good results need experiments, which cost time and can overfit the validation set.
- **Hard to explain.** A weight in a hidden layer has no direct business meaning.
- **Results vary.** Different random starting weights give slightly different models. In our solutions notebook, five seeds moved validation accuracy by about one percentage point.
- **No guarantee of the best solution.** With two hidden neurons, our network solved XOR from only 6 of 10 random starts.
- **Over-confident.** Softmax gives high probabilities even to strange inputs. It has no answer for "this is not a digit".

## 19. Critical discussion

### Comparing the methods

| Criterion | Perceptron | Logistic regression | Small MLP | Large MLP |
|---|---|---|---|---|
| **Churn, ROC-AUC** (5 folds) | not tested | 0.845 | 0.842 (16 neurons) | 0.791 (128 and 64 neurons) |
| **Churn, average precision** | not tested | 0.657 | 0.654 | 0.544 |
| **Digits, test accuracy** | not tested | 90.9% | 93.4% (128 neurons) | not tested |
| **Digits, macro precision and recall** | not tested | 0.908 and 0.909 | 0.935 and 0.934 | not tested |
| **Training time** | Very short | Under 0.1 s (churn), under 1 s (digits) | About 0.2 s (churn), a few seconds (digits) | About 2 s (churn) |
| **Interpretability** | High: one weight for each feature | High: weights and odds ratios | Low | Very low |
| **Computing needs** | Any computer | Any computer | A laptop | A laptop here, a GPU for big data |
| **Scalability** | Good: one row at a time | Good | Good with mini-batches | Good with mini-batches and a GPU |
| **Main limitation** | Only straight boundaries, no probabilities | Straight boundaries unless you add features | Settings to tune, results vary | Overfits small data |
| **Suitable for** | Teaching, simple online learning | Tables, credit scoring, any first model | Moderate non-linear patterns | Images, text and sound with plenty of data |

*Churn figures: [notebook 1](notebooks/01_perceptron_and_mlp_from_scratch.ipynb), `telco_churn`. Digit figures: [notebook 2](notebooks/02_mnist_with_keras.ipynb), 5,000 MNIST images. Times are from one shared computer and will differ on yours.*

### A Level 7 view

**What "universal" does and does not promise.** Cybenko (1989) proved that a network with one hidden layer of sigmoid neurons can approximate any continuous function on a bounded region as closely as we like. It is tempting to read this as "a neural network can solve anything". The theorem promises only that suitable weights *exist*. It does not say how many neurons are needed, that training will find those weights, or that the result will work on new data. The XOR experiment shows the gap: two neurons are enough in theory, and yet training fails from many random starts.

**Tables are different from pictures.** Our churn result is not an accident of one dataset. Grinsztajn, Oyallon and Varoquaux (2022) compared methods on 45 tabular datasets and found that tree-based models (Week 5) remained ahead of deep learning on medium-sized data, of about 10,000 rows. They suggest reasons: tables contain uninformative columns, their patterns are often irregular rather than smooth, and each column has its own meaning. Be careful with the claim, though. It concerns medium-sized tables, and research on networks for tables continues.

**Should a black box decide?** Rudin (2019) argues that for high-stakes decisions we should not build a black box and explain it afterwards. We should use a model that is interpretable from the start, because the later explanation can be wrong or misleading. The usual reply is that we would lose accuracy. In our churn experiment there was nothing to lose. The burden of proof should therefore lie with the person who proposes the network.

**Data, fairness and privacy.** A network learns the patterns in its training data, including unfair ones. With hidden layers it can rebuild a sensitive attribute from others: address, occupation and purchases may together reveal ethnicity or caste, even if that column was deleted. Removing the column is not enough. Test the error rates for each group.

**Commercial risk.** Ask what happens in year two. Who retrains the network when customers change? Who can maintain it when its author leaves? Can the firm explain a decision to a regulator? These costs often exceed a small gain in accuracy.

*For discussion:* a lender finds that a network is 1 percentage point more accurate than logistic regression, but it cannot give reasons. Rejected applicants in Nepal may have no other formal source of credit. Which model should it use, and who should decide?

## 20. Summary

- A neuron is a weighted sum, a bias and an activation. One neuron draws one straight boundary, so it cannot solve XOR.
- Hidden layers with non-linear activations build new features and bend the boundary.
- Forward propagation computes the answer. Backpropagation uses the chain rule to find one slope for each weight.
- The optimizer uses those slopes. The learning rate is usually the most important setting.
- On digits, the network beat logistic regression. On the churn table it did not. The type of data decides.

## 21. Further reading

- Géron (2019), chapter 10, *Introduction to Artificial Neural Networks with Keras*. **[Core]**
- Géron (2019), chapter 11, *Training Deep Neural Networks*, for optimizers. **[Core]**
- Zaki and Meira (2020), chapter 25, *Neural Networks*. **[Core]**
- Deisenroth, Faisal and Ong (2020), on vector calculus and backpropagation, if you need to refresh the mathematics.
- Rosenblatt, F. (1958) 'The perceptron: a probabilistic model for information storage and organization in the brain', *Psychological Review*, 65(6), pp. 386-408.
- Rumelhart, D. E., Hinton, G. E. and Williams, R. J. (1986) 'Learning representations by back-propagating errors', *Nature*, 323, pp. 533-536.
- Cybenko, G. (1989) 'Approximation by superpositions of a sigmoidal function', *Mathematics of Control, Signals and Systems*, 2, pp. 303-314.
- LeCun, Y., Bottou, L., Bengio, Y. and Haffner, P. (1998) 'Gradient-based learning applied to document recognition', *Proceedings of the IEEE*, 86(11), pp. 2278-2324.
- LeCun, Y., Bengio, Y. and Hinton, G. (2015) 'Deep learning', *Nature*, 521, pp. 436-444.
- Kingma, D. P. and Ba, J. (2015) 'Adam: a method for stochastic optimization', *3rd International Conference on Learning Representations (ICLR)*.
- Rudin, C. (2019) 'Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead', *Nature Machine Intelligence*, 1, pp. 206-215.
- Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022) 'Why do tree-based models still outperform deep learning on typical tabular data?', *Advances in Neural Information Processing Systems*, 35.

Full details are in [references](../docs/references.md).

## 22. Self-assessment questions

1. What does the bias of a neuron do?
2. Why can a perceptron not learn XOR, and how does a hidden layer help?
3. A network has 20 inputs, one hidden layer of 10 neurons and 3 outputs. How many parameters does it have?
4. Which output activation and which loss would you use to predict one of seven provinces?
5. What are the two numbers that you multiply to get the slope of a weight?
6. Training loss falls but validation loss rises after epoch 8. What is happening?
7. Your colleague uses a network with five layers for a table of 600 rows. Give two questions you would ask.

<details>
<summary>Check your answers</summary>

1. It moves the decision point. It lets the neuron say "yes" or "no" even when all inputs are 0.
2. One neuron draws one straight line, and no line separates the XOR classes. Hidden neurons create new features (such as OR and AND) in which the classes can be separated.
3. $(20 \times 10 + 10) + (10 \times 3 + 3) = 210 + 33 = 243$.
4. Softmax with cross-entropy, because there are seven exclusive classes.
5. The error signal of the neuron that the weight feeds, and the value that the weight carried.
6. Overfitting. Stop earlier, use a smaller network, add regularization or get more data.
7. For example: how does it compare with logistic regression in cross-validation, and how many parameters does it have compared with 600 rows? You could also ask whether anyone needs to explain its decisions.

</details>
