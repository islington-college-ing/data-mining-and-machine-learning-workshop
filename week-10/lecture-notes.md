# Week 10 lecture notes: Advanced deep learning

[Week 10 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Case study](#13-real-world-case-study-sorting-product-photos) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Explain convolution, filters, stride, padding, pooling and flattening, and calculate output sizes and parameter counts. (LO3)
- Build a convolutional neural network and compare it with classical machine learning in accuracy and time. (LO4, LO5)
- Explain how a recurrent network and an LSTM process a sequence, and work through one step by hand. (LO3, LO5)
- Describe the vanishing gradient problem and the common remedies. (LO5)
- Reduce overfitting with dropout, L2, early stopping and data augmentation, and tune the learning rate. (LO4, LO5)
- Judge critically whether deep learning is worth its cost for a given problem. (LO4, LO6)

## 2. Introduction

In Week 4 you built a network in which every input is connected to every neuron. It read digits well, but it had a weakness. When we moved a digit by two pixels, accuracy collapsed. The network did not know that a 7 on the left and a 7 on the right are the same thing.

This week we build knowledge about the data into the shape of the network.

- **Convolutional neural networks (CNNs)** assume that nearby pixels belong together and that a pattern can appear anywhere. They suit pictures.
- **Recurrent neural networks (RNNs)** assume that order matters and that the same rule applies at every time step. They suit sequences: demand by month, sensor readings, words.

An assumption that is built into a model is called an **inductive bias**. A correct one saves data and parameters. A wrong one does harm.

## 3. Why the topic matters

- **Pictures, sound and text are most of the world's data**, and classical models need a person to turn them into features first. Deep networks learn the features.
- **It is expensive to use badly.** Deep models cost more time, money and energy. Teams often choose them because they are fashionable.
- **The base for Week 11.** Transfer learning, large language models and generative AI all build on the ideas here.

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Filter** (kernel) | A small table of weights that slides over the input | 3 by 3 |
| **Convolution** | At each place: multiply, add up, write one number | Finding edges |
| **Channel** | One layer of the input or output | Red, green and blue are 3 channels |
| **Feature map** | The output of one filter: where was the pattern found? | An edge map |
| **Stride** | How far the filter moves at each step | 2 skips every second place |
| **Padding** | A border of zeros around the input | "same" keeps the size |
| **Pooling** | Keep one number from each small window | Max pooling keeps the largest |
| **Flatten** | Turn the feature maps into one long list | 5 x 5 x 32 becomes 800 |
| **Receptive field** | The part of the picture that one output can see | 5 by 5 after two 3 by 3 layers |
| **Hidden state** | The running summary in an RNN | $h_t$ |
| **Gate** | A number from 0 to 1 that controls how much passes | The forget gate |
| **Embedding** | A short list of learned numbers for each word | 16 numbers for "good" |
| **Dropout** | Randomly switch off some neurons while training | 40% |
| **Learning-rate schedule** | A plan that changes the learning rate during training | Cosine decay |
| **Walk-forward test** | Train on the past, test on the next period, move on, repeat | Forecast one year at a time |

## 5. Theoretical explanation

### 5.1 Why go deep?

A deep network builds complex patterns from simple ones: edges, then corners and textures, then parts, then objects (LeCun, Bengio and Hinton, 2015). Each layer re-uses the work of the layer before.

Depth has a cost. Signals must travel back through every layer when the network learns, and they can fade on the way (section 5.6).

### 5.2 Convolution

**Plain language.** Take a small table of weights. Lay it on the top-left corner of the picture. Multiply each weight by the pixel below it and add up. Write the answer down. Move one step and repeat.

**Analogy.** You check a long piece of cloth for flaws with a magnifying glass. You slide the glass over the cloth and ask the same question at every place. Your notes show *where* the answer was yes.

![A photo and the results of four filters: vertical edges, horizontal edges, blur and sharpen](visualizations/filters_on_photo.png)

*From [notebook 1](notebooks/01_convolution_from_scratch.ipynb). One small filter finds every edge in the picture. Original photo: danielbuechele, CC BY 2.0 (from scikit-learn), changed to grey and filtered.*

Two ideas save an enormous number of weights:

1. **Local connections.** Each output looks only at a small window.
2. **Shared weights.** Every window uses the same filter.

In a CNN the filters are not designed. They start as random numbers and are learned by backpropagation, like any other weight. Notebook 1 shows a random filter turning into an edge filter by gradient descent.

### 5.3 The CNN architecture

```mermaid
flowchart LR
    A["Picture<br/>28 x 28 x 1"] --> B["Convolution + ReLU<br/>26 x 26 x 16"]
    B --> C["Max pooling<br/>13 x 13 x 16"]
    C --> D["Convolution + ReLU<br/>11 x 11 x 32"]
    D --> E["Max pooling<br/>5 x 5 x 32"]
    E --> F["Flatten<br/>800"]
    F --> G["Dense + ReLU<br/>64"]
    G --> H["Softmax<br/>10 classes"]
```

| Part | What it does | Learns weights? |
|---|---|---|
| **Convolution** | Looks for patterns in small windows | Yes, few |
| **ReLU** | Adds the bend that makes depth useful | No |
| **Pooling** | Shrinks the map and forgets the exact position | No |
| **Flatten** | Turns the maps into a list | No |
| **Fully connected (dense)** | Combines everything into a decision | Yes, usually most of them |

LeCun and others (1998) used this design to read handwritten digits. Modern networks are far deeper, but the parts are recognizable.

**When to use it:** pictures, sound turned into pictures, and other data on a regular grid where neighbours are related. **When not to:** a customer table. Its columns have no natural order, so "neighbouring" columns mean nothing.

### 5.4 Recurrent neural networks

**Plain language.** An RNN reads a sequence one item at a time. It keeps a summary, the hidden state, and updates it at each step with the same weights.

**Analogy.** When you read a story, you do not start again at each word. You carry a summary in your head and update it.

```mermaid
flowchart LR
    x1["x1"] --> h1["h1"]
    x2["x2"] --> h2["h2"]
    x3["x3"] --> h3["h3"]
    h0["h0 = 0"] --> h1
    h1 -->|same weights| h2
    h2 -->|same weights| h3
    h3 --> y["Prediction"]
```

RNNs can be used in several ways: many inputs to one answer (sentiment, or next month's demand), or many to many (a label for each word, or translation).

### 5.5 The LSTM idea

A simple RNN re-writes its whole summary at every step, so old information is quickly lost. The **LSTM** (long short-term memory; Hochreiter and Schmidhuber, 1997) adds a second memory, the **cell state**. It is changed by adding and by scaling, not by full re-writing. **Gates** control it.

**Analogy.** A shopkeeper has a notebook. The *forget gate* decides which lines to cross out. The *input gate* decides which new lines to write. The *output gate* decides what to read aloud now.

The **GRU** (gated recurrent unit) is a simpler version with two gates. It has fewer parameters and often works about as well.

### 5.6 Vanishing and exploding gradients

Backpropagation multiplies one factor for each layer, or for each time step in an RNN. Many factors below 1 make the signal **vanish**. Many factors above 1 make it **explode**.

![Average slope in each layer of a deep network, for sigmoid, tanh and ReLU](visualizations/vanishing_gradients.png)

*From notebook 1: 8 hidden layers, before training. With sigmoid, the slopes near the output are tens of thousands of times larger than those near the input. Each grid line is a factor of ten.*

| Remedy | How it helps |
|---|---|
| ReLU instead of sigmoid in hidden layers | Its slope is 1 for positive inputs |
| Good starting weights (He or Xavier) | Keep the size of the signals steady |
| Batch normalization | Re-scales the values inside the network |
| Skip connections | Give the signal a shortcut around some layers |
| LSTM or GRU | A memory path with factors near 1 |
| Gradient clipping | Cuts very large gradients (against explosion) |

Bengio, Simard and Frasconi (1994) analyzed this problem for sequences and showed that it is a real obstacle and not only a matter of patience.

### 5.7 Preventing overfitting

| Tool | What it does | When to use it | Be careful |
|---|---|---|---|
| **More data** | Gives the network less to memorize | Always the first choice, if affordable | Must be like the real use |
| **Data augmentation** | Makes changed copies: moved, mirrored, brighter | Pictures and sound | The change must not alter the label. A mirrored "b" is a "d". |
| **Dropout** | Switches off random neurons in each training step, so none can be relied on alone (Srivastava and others, 2014) | Dense layers | Slows training. It is off when predicting. |
| **L2 (weight decay)** | Adds a penalty for large weights | Any layer | The loss now includes the penalty |
| **Early stopping** | Stops when validation loss stops improving | Nearly always, it also saves time | Uses up some of the honesty of the validation set |
| **Smaller network** | Has less capacity to memorize | Small data | Too small leads to underfitting |

**Analogy for dropout.** A football team trains with random players missing each day. Nobody can depend on one star, so everyone learns to play well.

![Training and validation accuracy with four settings](visualizations/regularization.png)

*From [notebook 2](notebooks/02_cnn_image_classification.ipynb), 1,000 training pictures. Dropout and augmentation close the gap by lowering training accuracy. Validation accuracy hardly changes. A small gap is not the goal in itself.*

### 5.8 Tuning the learning rate

If you can tune only one setting, tune the learning rate. Try values that differ by a factor of ten. Choose the largest one that is stable. Then add a **schedule**: large steps at first, small steps later.

![Validation loss for five learning rates](visualizations/learning_rates.png)

*0.0001 is too slow. 0.1 never learns: its loss stays at 2.30, the loss of guessing among ten classes. A rate of 0.01 with cosine decay gave the lowest loss.*

**Analogy.** Looking for a house in an unknown city, you first take a bus across town. When you are close, you walk.

## 6. Mathematical foundations

### 6.1 Convolution

For an input $X$ with one channel and a filter $K$ of size $f \times f$:

$$S_{ij} = \sum_{m=1}^{f}\sum_{n=1}^{f} X_{i+m-1,\;j+n-1}\, K_{mn} + b$$

- $S_{ij}$ is the output at row $i$ and column $j$.
- $m$ and $n$ count the rows and columns of the filter.
- $b$ is the bias, one for each filter.

With several input channels, the filter has a table of weights for each channel, and the results are added.

*A note for precise readers.* Mathematicians flip the filter before sliding it. Deep learning libraries do not, so they really compute "cross-correlation". Since the filter is learned, the difference has no effect.

**Equivariance.** If the input moves by $k$ pixels, the feature map moves by $k$ pixels too (except at the borders). This follows directly from shared weights.

### 6.2 The simple RNN

$$\mathbf{h}_t = \tanh\big(W_x \mathbf{x}_t + W_h \mathbf{h}_{t-1} + \mathbf{b}\big)$$

- $\mathbf{x}_t$ is the input at time $t$, and $\mathbf{h}_t$ is the hidden state.
- $W_x$ holds the weights for the input, and $W_h$ the weights for the memory.
- The same $W_x$, $W_h$ and $\mathbf{b}$ are used at every step.

Learning uses **backpropagation through time**: unroll the loop into a long chain and apply the chain rule. For one hidden unit:

$$\frac{\partial h_T}{\partial h_0} = \prod_{t=1}^{T} w_h\,(1 - h_t^2)$$

The factor $(1-h_t^2)$ is the slope of $\tanh$, which is never above 1. So if $\lvert w_h \rvert \lt 1$, the product must shrink exponentially with $T$.

### 6.3 The LSTM

With $\sigma$ for the sigmoid, $[\mathbf{h}_{t-1}, \mathbf{x}_t]$ for the two lists joined together, and $\odot$ for element-by-element multiplication:

$$\mathbf{f}_t = \sigma\big(W_f[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f\big) \qquad \mathbf{i}_t = \sigma\big(W_i[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_i\big)$$

$$\mathbf{o}_t = \sigma\big(W_o[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_o\big) \qquad \tilde{\mathbf{c}}_t = \tanh\big(W_c[\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_c\big)$$

$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t \qquad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$$

- $\mathbf{f}_t$, $\mathbf{i}_t$ and $\mathbf{o}_t$ are the forget, input and output gates.
- $\tilde{\mathbf{c}}_t$ is the new content that could be written.
- $\mathbf{c}_t$ is the cell state.

**Why it helps.** Along the cell state, the direct effect of $c_{t-1}$ on $c_t$ is just $f_t$. If the network learns to hold $f_t$ near 1, the signal survives. After 20 steps, $0.97^{20} = 0.54$ is left, while $0.5^{20}$ is about one millionth.

![Signal left after up to 40 steps for two simple RNNs and an LSTM cell](visualizations/memory_through_time.png)

*From [notebook 3](notebooks/03_rnn_sequences.ipynb).*

### 6.4 L2, dropout and the learning-rate schedule

$$L_{\text{total}} = L_{\text{data}} + \lambda \sum_j w_j^2 \qquad \eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)$$

- $\lambda$ (lambda) sets the strength of the penalty on the weights $w_j$.
- $\eta_0$ is the first learning rate, $t$ is the current step, and $T$ is the total number of steps. This is **cosine decay**: it starts at $\eta_0$ and ends at 0.

Dropout with rate $r$ sets a share $r$ of the values to 0 during training and divides the rest by $1-r$, so that the expected total stays the same.

## 7. Important formulas

| Formula | Symbols | What it calculates, and when to use it | Example and how to read it |
|---|---|---|---|
| $\left\lfloor\frac{n+2p-f}{s}\right\rfloor + 1$ | $n$ input width, $p$ padding, $f$ filter width, $s$ stride | Output width of a convolution or pooling layer. Use it to check a design. | $(28 + 0 - 3)/1 + 1 = 26$. The map is 26 wide. |
| $(f^2 c_{\text{in}} + 1)\, c_{\text{out}}$ | $c_{\text{in}}$ input channels, $c_{\text{out}}$ filters | Parameters of a convolution layer. | $(9 \times 16 + 1) \times 32 = 4{,}640$. Independent of the picture size. |
| $(d + u)\,u + u$ | $d$ input features, $u$ hidden units | Parameters of a simple RNN. | $(1 + 16) \times 16 + 16 = 288$. Independent of the sequence length. |
| $4\big((d+u)\,u + u\big)$ | as above | Parameters of an LSTM. | $1{,}152$. Four times the simple RNN. |
| $h_t = \tanh(w_x x_t + w_h h_{t-1} + b)$ | $x_t$ input, $h_{t-1}$ old state | One RNN step. | With $w_x = 0.5$, $w_h = 0.8$, $b = 0$, $x = 2$, $h = 0.4621$: $\tanh(1.3697) = 0.8786$ |
| $c_t = f_t c_{t-1} + i_t \tilde{c}_t$ | $f_t$, $i_t$ gates, $\tilde{c}_t$ new content | The LSTM memory update. | $0.9(2) + 0.5(1) = 2.3$. Most of the old memory is kept. |
| $r_{\text{new}} = r + (f-1)$ | $r$ receptive field so far, stride 1 | How much of the picture one output sees. | $3 + 2 = 5$ after two 3 by 3 layers |
| $\eta_t = \frac{\eta_0}{2}(1 + \cos\frac{\pi t}{T})$ | $\eta_0$ start rate, $t$ step, $T$ total | The learning rate at step $t$. | Half-way: $\frac{0.01}{2}(1 + 0) = 0.005$ |

## 8. Step-by-step numerical examples

### Example 1: convolution of a 4 by 4 input with a 2 by 2 filter

$$X = \begin{bmatrix} 1&2&0&1\\ 3&1&1&0\\ 0&2&4&1\\ 1&0&2&3 \end{bmatrix} \qquad K = \begin{bmatrix} 1&0\\ 0&1 \end{bmatrix}$$

**Step 1. Output size.** $(4 - 2)/1 + 1 = 3$, so the output is 3 by 3.

**Step 2. Nine windows.** This filter adds the top-left and bottom-right values of each window.

| | Column 1 | Column 2 | Column 3 |
|---|---|---|---|
| **Row 1** | $1 + 1 = 2$ | $2 + 1 = 3$ | $0 + 0 = 0$ |
| **Row 2** | $3 + 2 = 5$ | $1 + 4 = 5$ | $1 + 1 = 2$ |
| **Row 3** | $0 + 0 = 0$ | $2 + 2 = 4$ | $4 + 3 = 7$ |

**Interpretation.** The largest answer, 7, is at the bottom right, where there is a bright diagonal (4 and 3). The filter is a small diagonal detector.

### Example 2: max pooling

Apply 2 by 2 max pooling with stride 2 to the same $X$.

- Top left: 1, 2, 3, 1. Largest: **3**
- Top right: 0, 1, 1, 0. Largest: **1**
- Bottom left: 0, 2, 1, 0. Largest: **2**
- Bottom right: 4, 1, 2, 3. Largest: **4**

$$\begin{bmatrix} 3&1\\ 2&4 \end{bmatrix}$$

**Interpretation.** Three quarters of the numbers are gone. We still know that something strong was found at the bottom right, but not exactly where.

### Example 3: sizes and parameters of a whole CNN

| Layer | Size | Parameters |
|---|---|---:|
| Input | 28 x 28 x 1 | 0 |
| 16 filters of 3 x 3 | $28 - 3 + 1 = 26$: 26 x 26 x 16 | $(9 \times 1 + 1) \times 16 = 160$ |
| Max pooling 2 x 2 | 13 x 13 x 16 | 0 |
| 32 filters of 3 x 3 | $13 - 3 + 1 = 11$: 11 x 11 x 32 | $(9 \times 16 + 1) \times 32 = 4{,}640$ |
| Max pooling 2 x 2 | $\lfloor 11/2 \rfloor = 5$: 5 x 5 x 32 | 0 |
| Flatten | 800 | 0 |
| Dense 64 | 64 | $800 \times 64 + 64 = 51{,}264$ |
| Dense 10 | 10 | $64 \times 10 + 10 = 650$ |
| **Total** | | **56,714** |

**Interpretation.** The convolution layers hold only 4,800 parameters. The first dense layer holds 90%, so dropout belongs there.

### Example 4: an RNN reads three numbers

Let $w_x = 0.5$, $w_h = 0.8$, $b = 0$, $h_0 = 0$ and $x = (1, 2, 0)$.

1. $h_1 = \tanh(0.5 \times 1 + 0.8 \times 0) = \tanh(0.5) = 0.4621$
2. $h_2 = \tanh(0.5 \times 2 + 0.8 \times 0.4621) = \tanh(1.3697) = 0.8786$
3. $h_3 = \tanh(0.5 \times 0 + 0.8 \times 0.8786) = \tanh(0.7029) = 0.6062$

**How much does $h_0$ still matter?** Multiply the three factors $w_h(1 - h_t^2)$: $0.8(0.7864) = 0.6292$, then $0.8(0.2280) = 0.1824$, then $0.8(0.6325) = 0.5060$. The product is $0.0581$.

**Interpretation.** At step 3 the input is 0, but the state is 0.61: the network remembers. Yet after only three steps, a change in the first state has 6% of its original effect.

## 9. Algorithm explanation

**Training a CNN.**

1. Scale the pixels to between 0 and 1. Keep the picture shape, with a channel dimension.
2. Stack convolution and pooling layers. It is common to double the filters when the map halves.
3. Flatten, add a dense layer and a softmax output.
4. Choose cross-entropy, Adam and a learning rate.
5. Train in batches. Watch training and validation curves.
6. If the gap grows: early stopping, augmentation, dropout. If both are poor: train longer, or use a larger network.
7. Compare with a classical baseline, then use the test set once.

**Forecasting with an LSTM.**

1. Split **by time**. The test period comes last.
2. Remove the trend, or express each window relative to its last value. Scale with training data only.
3. Cut the series into windows: the last $w$ values as input, the next as target.
4. Train on early windows. Test with a walk-forward.
5. Compare with a seasonal rule and with linear regression on the same windows.

## 10. Algorithm pseudocode

```text
CONVOLVE(image X of size n x n, filter K of size f x f, stride s, padding p, bias b)
    put p rows and columns of zeros around X
    m <- floor((n + 2p - f) / s) + 1
    for i = 0 to m - 1
        for j = 0 to m - 1
            window <- the f x f block of X that starts at row i*s, column j*s
            S[i, j] <- sum(window * K) + b
    return S

RNN(sequence x[1..T], weights Wx, Wh, bias b)
    h <- 0
    for t = 1 to T
        h <- tanh(Wx x[t] + Wh h + b)
    return h

WALK-FORWARD(series, model, start of testing, step length)
    while there is data left to test
        train the model on everything before the test block
        forecast the test block, one step at a time
        store the errors, then move the test block forward
    return the errors
```

## 11. Python implementation

```python
import numpy as np


def conv2d(image, kernel, stride=1, padding=0):
    image, f = np.pad(image, padding), kernel.shape[0]
    size = (image.shape[0] - f) // stride + 1
    out = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            window = image[i * stride : i * stride + f, j * stride : j * stride + f]
            out[i, j] = (window * kernel).sum()
    return out


X = np.array([[1, 2, 0, 1], [3, 1, 1, 0], [0, 2, 4, 1], [1, 0, 2, 3]])
print(conv2d(X, np.array([[1, 0], [0, 1]])))  # last value: 7

h = 0.0
for x in (1, 2, 0):  # a simple RNN
    h = np.tanh(0.5 * x + 0.8 * h)
print(round(h, 4))  # 0.6062
```

A CNN and an LSTM in Keras:

```python
cnn = keras.Sequential([
    keras.Input((28, 28, 1)),
    layers.Conv2D(16, 3, activation="relu"),
    layers.MaxPooling2D(2),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(2),
    layers.Flatten(),
    layers.Dropout(0.25),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax"),
])

forecaster = keras.Sequential([
    keras.Input((24, 1)),  # 24 time steps, 1 feature
    layers.LSTM(16),
    layers.Dense(1),
])
```

Notebook 2 also has a CIFAR-10 example for colour pictures. It is marked as not run, because it needs a large download.

## 12. Visual illustrations

![Sixteen learned filters and six feature maps of an ankle boot](visualizations/filters_and_maps.png)

*Filters learned from pictures of clothes, and what six of them see. Some keep the whole shape and others react to one edge.*

![A trainer, its edges, the same trainer moved down and its edges](visualizations/shifted_edges.png)

*When the object moves, its feature map moves with it.*

![Accuracy of four models when the test pictures are moved by zero to three pixels](visualizations/shift_robustness.png)

*All models suffer when pictures move. The CNN suffers least, but it is not immune.*

![Forecasts of three models on synthetic electricity demand](visualizations/demand_forecasts.png)

*Synthetic data. The LSTM on relative values and the linear regression follow the truth closely. The LSTM on raw values cannot follow the growth.*

## 13. Real-world case study: sorting product photos

| Step | Answer |
|---|---|
| **Problem** | An online shop receives many product photos a day and must place each one in a category |
| **Why it matters** | A product in the wrong category is not found and not sold. Sorting by hand is slow. |
| **Target** | One of ten clothing classes, so this is classification |
| **Data** | 6,000 real pictures from Fashion-MNIST for training, 2,000 for testing |
| **Baseline** | About 10% by guessing |
| **Classical models** | Logistic regression 83.0%, random forest 84.2%, SVM 86.4% |
| **CNN** | 87.4%. Its lead over the SVM is close to the random error (the standard error is 0.7 points). |
| **Where they differ** | With pictures moved by two pixels, the CNN keeps 77% and the SVM falls to 58% |
| **Weak class** | Shirts: recall 0.70 even for the CNN. They are confused with T-shirts, pullovers and coats. |
| **Limitations** | Studio pictures, 28 by 28 pixels, grey. Real phone photos have backgrounds, shadows and people. |
| **Ethical risk** | If sellers appear in photos, their faces are personal data. Small sellers with poor cameras may get worse results. |
| **Commercial risk** | A confident wrong category hides a product. New product types appear that the model has never seen. |
| **Deployment** | Suggest the category and let the seller confirm. Store corrections and retrain. Start from a pre-trained network (Week 11). |

All figures are from [notebook 2](notebooks/02_cnn_image_classification.ipynb).

## 14. Dataset explanation

| Dataset | Kind | Size | Used for |
|---|---|---:|---|
| Fashion-MNIST | **Real** (Zalando, MIT licence) | 6,000 + 2,000 of 70,000 pictures | CNN against classical models |
| `movie_sentences` | **Real** (Pang and Lee, 2005) | 10,662 sentences | Sentiment analysis |
| Monthly electricity demand | **Synthetic**, made in notebook 3 | 240 months | Forecasting |
| MNIST, small version | **Real** | 256 digits | Measuring vanishing gradients |
| One photo from scikit-learn | **Real** (CC BY 2.0) | 1 | Showing filters |
| CIFAR-10 | **Real** (Krizhevsky, 2009) | 60,000 colour pictures | Optional code, not run |

Sources and licences are in the [dataset catalogue](../docs/dataset-catalog.md).

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md).

## 16. Expected learning outcomes

After the workshop you should have your own convolution function that agrees with Keras, a trained CNN with a fair comparison, a tested forecasting model, and an honest view of when deep learning did and did not help.

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| No channel dimension | Keras expects 28 x 28 x 1 | `X[..., None]` |
| Splitting a time series at random | The model sees the future | Walk-forward test |
| Scaling with the whole series | The test period leaks into training | Use training data only |
| Feeding a growing series to an LSTM | Networks do not extrapolate a trend well | Use changes or ratios |
| Augmentation that changes the label | A mirrored digit may be a different sign | Choose changes that keep the meaning |
| Comparing with no classical model | You cannot show the extra cost was worth it | Always run one with sensible settings |
| Reporting the best of many seeds | It is luck | Report the average and the spread |
| Judging regularization by the gap alone | A small gap with poor accuracy is underfitting | Look at validation performance |

## 18. Limitations

- **Hungry for data and computing.** In class we use small versions. Results on full datasets need hours or a GPU.
- **Not robust by default.** Moving a picture by a few pixels hurt every model we tested.
- **Hard to explain.** Feature maps show what a filter reacts to. They do not show why a decision was made.
- **Sensitive to settings.** A learning rate ten times too high gave 11% accuracy, close to guessing.
- **RNNs are slow.** They must read step by step, so the work cannot be done in parallel. For long texts they have largely been replaced by **transformers** (Week 11).
- **Our evidence is limited.** One dataset for each task, one split, and small networks.

## 19. Critical discussion

### Comparing the methods

**Pictures: 6,000 training and 2,000 test pictures, Fashion-MNIST ([notebook 2](notebooks/02_cnn_image_classification.ipynb))**

| Criterion | Logistic regression | Random forest | SVM (RBF kernel) | CNN |
|---|---|---|---|---|
| **Accuracy** | 83.0% | 84.2% | 86.4% | 87.4% |
| **Macro precision and recall** | 0.835 and 0.833 | 0.843 and 0.843 | 0.869 and 0.866 | 0.880 and 0.876 |
| **Accuracy after a 2-pixel shift** | 53% | 61% | 58% | 77% |
| **Training time** | About 1 s | About 4 s | About 4 s | About 11 s |
| **Interpretability** | Medium: one weight map for each class | Low | Low | Low |
| **Computing needs** | Low | Low | Memory grows with the data | High, a GPU for large data |
| **Scalability** | Good | Good, trees can be built in parallel | Poor for very many rows | Good with batches and a GPU |
| **Main limitation** | Straight boundaries | Treats pixels as unrelated columns | Slow to predict | Many settings, needs data |
| **Suitable for** | A first baseline | Tables, quick checks | Small sets of clean, centred pictures | Real photos, large data |

**Sequences ([notebook 3](notebooks/03_rnn_sequences.ipynb))**

| Task | Simple rule | Classical model | LSTM |
|---|---|---|---|
| **Forecast, MAE** (synthetic demand, 48 months) | 4.78 (same month last year plus growth) | 4.37 (linear regression) | 4.51 (relative values), 12.97 (raw values) |
| **Sentiment, accuracy** (2,133 sentences) | 50% | 77.3% (TF-IDF and logistic regression) | 76.1% |
| **Sentiment, precision and recall** | | 0.764 and 0.791 | 0.773 and 0.739 |
| **Training time** | None | Under 1 s | 6 to 10 s |
| **Parameters** | None | 25 (forecast), 21,256 (sentiment) | 1,169 (forecast), 98,145 (sentiment) |
| **Interpretability** | Full | High | Low |

*Times are from one shared computer and will differ on yours.*

### A Level 7 view

**Near ties are results too.** On 6,000 pictures the CNN led by one point, on sentiment the classical model led by one point, and on forecasting the two were level. None of these gaps is far outside random error. A careless report would declare three winners. A careful one says: *with small data, deep models gave no clear gain here, except in robustness to moved pictures.*

**The forecasting literature supports this caution.** Makridakis, Spiliotis and Assimakopoulos (2018) compared eight machine learning methods with eight statistical ones on 1,045 monthly series. The statistical methods were more accurate and needed much less computing. The scope of that study matters: short, single series. Where thousands of related series are trained together, or extra inputs exist, the conclusion may differ.

**Good test scores can hide shortcuts.** Geirhos and others (2020) describe **shortcut learning**: rules that work on the benchmark but fail in the real world. A network may recognize a cow by the green field behind it. Our own shift experiment is a mild example. All four models had learned that clothes sit in the middle of the picture. The remedy is testing on data collected in a *different* way, not only on a random split of the same collection.

**Average accuracy can hide unfairness.** Buolamwini and Gebru (2018) tested three commercial systems that guess gender from faces. Error rates reached 34.7% for darker-skinned women and at most 0.8% for lighter-skinned men. One cause was training and test data with mostly lighter-skinned faces. Before a face or voice system built abroad is used in Nepal, it must be tested on people in Nepal.

**Privacy.** Pictures and messages contain more than the task needs: faces, homes, names. Collect the minimum, keep it for a short time, and ask for consent.

**Cost and commercial risk.** Count all costs: labelling, GPUs, electricity, specialists, retraining and downtime. A 1% gain on a task with small stakes rarely pays for them. There is also dependence risk, if only one person or one vendor can maintain the model.

*For discussion:* an electricity utility wants to buy an LSTM forecasting system. The seller shows excellent results on a random split of the last ten years. What exactly is wrong with this evidence, and what test would you require before signing?

## 20. Summary

- Convolution slides one small, learned filter over the whole input. Sharing weights saves parameters and finds patterns anywhere.
- Pooling shrinks the maps. Dense layers make the decision and hold most of the parameters.
- An RNN keeps a running summary. An LSTM protects it with gates, so gradients can survive.
- Vanishing gradients come from multiplying many small factors, across layers or across time.
- Fight overfitting with more data, augmentation, dropout, L2 and early stopping. Tune the learning rate first.
- With small data, classical models were as good or nearly as good in our tests. Always compare.

## 21. Further reading

- Géron (2019), chapter 14, *Deep Computer Vision Using Convolutional Neural Networks*. **[Core]**
- Géron (2019), chapter 15, *Processing Sequences Using RNNs and CNNs*. **[Core]**
- Géron (2019), chapter 11, *Training Deep Neural Networks*, for vanishing gradients, regularization and schedules. **[Core]**
- Zaki and Meira (2020), chapter 26, *Deep Learning*. **[Core]**
- Bengio, Y., Simard, P. and Frasconi, P. (1994) 'Learning long-term dependencies with gradient descent is difficult', *IEEE Transactions on Neural Networks*, 5(2), pp. 157-166.
- Hochreiter, S. and Schmidhuber, J. (1997) 'Long short-term memory', *Neural Computation*, 9(8), pp. 1735-1780.
- LeCun, Y., Bottou, L., Bengio, Y. and Haffner, P. (1998) 'Gradient-based learning applied to document recognition', *Proceedings of the IEEE*, 86(11), pp. 2278-2324.
- Pang, B. and Lee, L. (2005) 'Seeing stars: exploiting class relationships for sentiment categorization with respect to rating scales', *Proceedings of the 43rd Annual Meeting of the ACL*, pp. 115-124.
- Krizhevsky, A. (2009) *Learning multiple layers of features from tiny images*. Technical report, University of Toronto.
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov, R. (2014) 'Dropout: a simple way to prevent neural networks from overfitting', *Journal of Machine Learning Research*, 15, pp. 1929-1958.
- LeCun, Y., Bengio, Y. and Hinton, G. (2015) 'Deep learning', *Nature*, 521, pp. 436-444.
- Xiao, H., Rasul, K. and Vollgraf, R. (2017) 'Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms', *arXiv*, 1708.07747.
- Buolamwini, J. and Gebru, T. (2018) 'Gender shades: intersectional accuracy disparities in commercial gender classification', *Proceedings of Machine Learning Research*, 81, pp. 77-91.
- Makridakis, S., Spiliotis, E. and Assimakopoulos, V. (2018) 'Statistical and machine learning forecasting methods: concerns and ways forward', *PLoS ONE*, 13(3), e0194889.
- Geirhos, R., Jacobsen, J.-H., Michaelis, C. and others (2020) 'Shortcut learning in deep neural networks', *Nature Machine Intelligence*, 2, pp. 665-673.

Full details are in [references](../docs/references.md).

## 22. Self-assessment questions

1. Give two reasons why a convolution layer needs far fewer parameters than a dense layer.
2. A 64 by 64 picture passes through a filter of width 5 with stride 1 and no padding, then 2 by 2 max pooling. How wide is the result?
3. How many parameters does `Conv2D(8, 5)` have for a colour picture?
4. Why does a simple RNN forget events from long ago, and what does an LSTM change?
5. Training accuracy is 99% and validation accuracy is 80%. Name three tools you could try, and say how each works.
6. Your loss stays at 2.30 on a ten-class problem. What do you suspect?
7. Why is a random split wrong for forecasting?

<details>
<summary>Check your answers</summary>

1. Each output is connected only to a small window, and all windows share the same weights.
2. $64 - 5 + 1 = 60$, then $60/2 = 30$.
3. $(5 \times 5 \times 3 + 1) \times 8 = 608$.
4. The signal is multiplied by a factor below 1 at each step, so it shrinks exponentially. The LSTM adds a cell state that is updated by addition, with a forget gate that can stay near 1.
5. For example: early stopping (stop when validation loss stops improving), dropout (switch off random neurons while training), augmentation (train on changed copies). More data also works.
6. The network is guessing, because $\ln(10) = 2.30$. The learning rate is probably far too high. Check the labels and the scaling of the input too.
7. The model would train on months after the ones it must predict. In real use the future is unknown, so the score would be too optimistic.

</details>
