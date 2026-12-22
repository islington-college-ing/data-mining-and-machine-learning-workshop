# Week 1 exercises

[Week 1 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

Try each question before opening the solutions. Python questions can be done in a copy of either notebook.

## Beginner: check the ideas

**B1.** Label each task as classification, regression or clustering.
a) Predict tomorrow's maximum temperature in Pokhara. b) Sort email into spam and not spam. c) Group hotel guests by behaviour, with no labels. d) Predict which of seven provinces a call came from.

**B2.** For the loan data in `load("nepal_loans")`, name the observation, three features and the target.

**B3.** Give the type of each column (nominal, ordinal, discrete or continuous): province; number of late payments; income; satisfaction rated low, medium or high.

**B4.** *(Python)* Load `nepal_loans`. How many rows are there? Which columns have missing values, and what share is missing?

**B5.** *(Numerical)* Six daily sales figures are 12, 15, 11, 14, 13 and 61 (thousand rupees). Calculate the mean and the median. Which describes a normal day better, and why?

## Intermediate: use and change the code

**I1.** *(Python)* Compare the drop-out rate for students with and without a part-time job. Show it as a table and a chart.

**I2.** *(Numerical and Python)* Calculate the correlation between $x = [1, 2, 3, 4]$ and $y = [2, 4, 5, 9]$ by hand. Check it with NumPy.

**I3.** *(Python)* Write your own `knn_predict` function without looking at the notes. Test it on Iris petal measurements with a 70/30 split and `k = 5`. Compare it with `KNeighborsClassifier`.

**I4.** *(Python)* A model for the wallet data in `load("wallet_transactions")` always answers "not fraud". What is its accuracy? How much fraud does it catch?

## Advanced: analyze and evaluate

**A1.** *(Python)* In notebook 2, the best `k` came from one random split. Repeat the search with 30 different values of `random_state`. Plot how often each `k` wins. What do you conclude about single splits?

**A2.** *(Critical evaluation)* A vendor offers a drop-out model with "94% accuracy, proven on 5,000 students". List five questions you would ask before buying, and say why each matters.

**A3.** *(Algorithm selection)* For each scenario choose supervised or unsupervised learning, name a suitable first model, and state one risk.
a) A bank has ten years of loans marked repaid or not. b) A new online shop wants to understand its customers. c) A hospital wants to forecast beds needed next week.

**A4.** *(Discussion, Master's level)* Breiman's "two cultures" contrast explanation with prediction. Argue in about 200 words which matters more for a bank's loan decisions. Support your view with at least one source.

## Independent challenge

**C1.** Choose any dataset from the [catalogue](../../docs/dataset-catalog.md) that this week did not use. Produce a one-page EDA with exactly four charts. Each chart needs one sentence saying what it shows and one saying what it does **not** show. Finish with one question the data can answer and one it cannot.

*There is no single correct answer. The solutions notebook gives a marking checklist.*

## Exam-style short answers

**E1.** Distinguish between data mining and machine learning. *(4 marks)*

**E2.** Explain overfitting with an example, and describe two ways to reduce it. *(6 marks)*

**E3.** "Our fraud detector is 99% accurate." Critically evaluate this claim. *(5 marks)*
