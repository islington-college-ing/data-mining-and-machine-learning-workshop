# Week 4 exercises

[Week 4 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

Try each question before opening the solutions. Python questions can be done in a copy of either notebook.

## Beginner: check the ideas

**B1.** *(Conceptual)* Give the correct term for each description.
a) A number that says how strongly one input counts. b) A number added to the total whatever the inputs are. c) The function that stops a stack of layers from being one straight line. d) A layer between the input and the output. e) One full pass through the training data.

**B2.** *(Numerical)* A neuron has weights $(0.4, -0.2)$ and bias $0.1$. The input is $(2, 3)$. Calculate $z$, and then the output with sigmoid, tanh and ReLU.

**B3.** *(Numerical)* A network has 12 inputs, hidden layers of 8 and 4 neurons, and 1 output. How many parameters does it have? Check with Keras.

**B4.** *(Conceptual)* For each task give the number of output neurons, the output activation and the loss.
a) Will this loan default? b) Which digit is in this picture? c) What is the price of this house?

**B5.** *(Python)* Train `Perceptron` on OR and on NAND (NAND is 0 only when both inputs are 1). How many epochs does each need? What is the sign of the weights for NAND, and why?

## Intermediate: use and change the code

**I1.** *(Numerical)* A network has one input, one hidden sigmoid neuron and one sigmoid output, with no biases. The input is $x = 2$, the weights are $w_1 = 0.5$ and $w_2 = 1$, and the truth is $y = 1$. Calculate the output, the cross-entropy loss and both slopes. Update both weights with learning rate 1. Does the loss fall?

**I2.** *(Numerical and Python)* A weight starts at $w = 1$. The slope is 4 in step 1 and 2 in step 2. With learning rate 0.1, calculate the weight after two steps with SGD, momentum ($\beta = 0.9$) and Adam ($\beta_1 = 0.9$, $\beta_2 = 0.999$). What do you notice about the size of Adam's steps?

**I3.** *(Python)* Use `load("hotel_bookings")` with the target `cancelled` (synthetic data). Compare logistic regression with networks of three different sizes, using 5-fold cross-validation and ROC-AUC. Which would you choose?

**I4.** *(Algorithm selection)* Choose logistic regression, linear regression or a neural network for each, with a reason.
a) A cooperative has 900 past loans, and the regulator asks for a reason for each refusal. b) A bank has 400,000 scanned cheques and wants to read the amounts. c) A hotel has 60 monthly occupancy figures and wants to estimate next month.

## Advanced: analyze and evaluate

**A1.** *(Mathematics and Python)* Show with algebra that two dense layers with no activation between them are equal to one dense layer. Confirm it with random matrices in NumPy. Then put a ReLU between them and test again.

**A2.** *(Critical evaluation)* A company offers your bank a credit model: "Our deep neural network has 91% accuracy on 20,000 borrowers. It is too advanced to explain, but it is always right in our tests." List five concerns, and for each say what evidence you would ask for.

**A3.** *(Python and business decision)* A telephone company will offer a discount to customers who may leave (`load("telco_churn")`). Assume the offer costs Rs 1,000 for each customer contacted, losing a customer costs Rs 10,000, and half of the leavers who get the offer stay. Compare logistic regression with a small network at every cut-off from 0 to 0.9. Which matters more, the model or the cut-off?

**A4.** *(Discussion, Master's level)* "Cybenko (1989) proved that one hidden layer is enough, so deep networks are unnecessary." Critically discuss this statement in about 250 words. Use at least two sources and one result from this week's notebooks.

## Independent challenge

**C1.** Choose `hydropower_sensors` or `wallet_transactions` from the [catalogue](../../docs/dataset-catalog.md). Both are synthetic and have a rare positive class. Decide whether a neural network is worth using. Include a baseline, logistic regression, at least three network settings, a suitable measure for a rare class, and the spread over folds or seeds. Finish with a recommendation of about 150 words for a manager.

*There is no single correct answer. The solutions notebook gives a marking checklist.*

## Exam-style short answers

**E1.** Compare a perceptron with a multilayer perceptron. *(5 marks)*

**E2.** Explain how backpropagation calculates the slope of the loss for a weight in a hidden layer. *(6 marks)*

**E3.** "Neural networks always outperform logistic regression." Critically evaluate this claim, with evidence. *(7 marks)*
