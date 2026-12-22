# Week 10 exercises

[Week 10 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

Try each question before opening the solutions. Python questions can be done in a copy of a notebook.

## Beginner: check the ideas

**B1.** *(Conceptual)* Give the correct term for each description.
a) A small table of weights that slides over a picture. b) The number of pixels it moves at each step. c) A border of zeros around the picture. d) Keeping only the largest value of each small window. e) Turning feature maps into one long list. f) The running summary inside an RNN.

**B2.** *(Numerical)* Convolve $X$ with $K$ (stride 1, no padding). Then apply ReLU, and then max pooling over the whole result.

$$X = \begin{bmatrix} 1&0&2\\ 0&3&1\\ 2&1&0 \end{bmatrix} \qquad K = \begin{bmatrix} 1&-1\\ 0&1 \end{bmatrix}$$

**B3.** *(Numerical)* Give the output width.
a) Input 32, filter 5, stride 1, no padding. b) Input 28, filter 3, stride 1, padding 1. c) Input 64, filter 3, stride 2, padding 1. d) Input 13, max pooling of width 2 with stride 2.

**B4.** *(Numerical)* Count the parameters, then check with Keras.
a) `Conv2D(32, 3)` on a colour picture. b) `Conv2D(64, 3)` on 32 channels. c) `MaxPooling2D(2)`. d) `SimpleRNN(10)` with 5 input features. e) `LSTM(10)` with 5 input features.

**B5.** *(Conceptual)* Say what is happening and what you would try.
a) Training accuracy is 99%, validation accuracy is 78%, and validation loss has been rising since epoch 6. b) The loss is 2.30 in every epoch of a ten-class task. c) Training and validation accuracy are both 70% and still rising at the last epoch.

## Intermediate: use and change the code

**I1.** *(Numerical)* A simple RNN has $w_x = 0.6$, $w_h = -0.4$, $b = 0.1$ and $h_0 = 0$. Calculate $h_1$ and $h_2$ for $x = (1, 3)$. Then update one LSTM cell: $c_{t-1} = 2$, forget gate 0.9, input gate 0.5, new content $-1$ and output gate 0.6. What are $c_t$ and $h_t$?

**I2.** *(Python)* Design a 3 by 3 filter that finds diagonal edges. Apply it to four pictures from Fashion-MNIST. What must be true of the sum of the weights, so that flat areas give 0?

**I3.** *(Python)* Train a small CNN on 1,500 pictures for 25 epochs, once without and once with `keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)`. Compare the number of epochs, the time, the validation loss and the accuracy.

**I4.** *(Algorithm selection)* Choose a suitable first model for each, give a reason, and name one risk.
a) A cooperative has 5,000 loan records with 15 columns. b) An agriculture office has 2,000 labelled photos of maize leaves and wants to detect disease. c) A hotel has 60 months of occupancy figures. d) A mobile-wallet company wants to sort 20,000 customer messages into complaint and not complaint.

## Advanced: analyze and evaluate

**A1.** *(Python and critical evaluation)* Rebuild the synthetic demand series of notebook 3. Train a random forest and a linear regression on 24-month windows. Measure the error with a random split, and again with the last 48 months as the test set. Explain the difference. Which score would you report?

**A2.** *(Critical evaluation)* A company offers a hospital in Kathmandu "a deep learning system that reads chest X-rays with 98% accuracy". Write six questions for the seller. Explain the reason for each, using at least one published source.

**A3.** *(Mathematics)* Show that two convolution layers with 3 by 3 filters (stride 1) have the same receptive field as one layer with 5 by 5 filters. Compare the number of parameters for 32 channels in and out, ignoring biases. Give one more advantage of the two-layer design.

**A4.** *(Discussion, Master's level)* "LSTMs are made for time series, so they are the best choice for business forecasting." Critically discuss this statement in about 250 words. Use at least two sources and one result from notebook 3, and mention the limits of your own evidence.

## Independent challenge

**C1.** Choose one task: improve the sentiment model on `movie_sentences`, or improve the recall of "Shirt" on Fashion-MNIST, or forecast `electricity_demand` for one country in `nepal_energy`. Start with a trivial baseline and a classical model. Then build a network, work out its sizes and parameters by hand, and test at least two tools against overfitting, one at a time. Finish with a recommendation of about 200 words that includes cost and risk. If the network does not win, say so: that is a valid result.

*There is no single correct answer. The solutions notebook gives a marking checklist.*

## Exam-style short answers

**E1.** Describe the parts of a convolutional neural network and the job of each. *(6 marks)*

**E2.** Explain the vanishing gradient problem in recurrent networks, and how an LSTM reduces it. *(6 marks)*

**E3.** A shop has 3,000 product photos and its manager says: "We have pictures, so we need a deep CNN." Critically evaluate this statement, with evidence. *(8 marks)*
