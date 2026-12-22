# Week 5 exercises

[Week 5 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

Try each question before opening the solutions. Python questions can be done in a copy of any of this week's notebooks.

## Beginner: check the ideas

**B1.** *(Conceptual)* In one sentence each, explain: root, leaf, depth, pure node.

**B2.** *(Numerical)* A group of eight loans has 3 defaults and 5 repaid. Calculate the entropy and the Gini impurity. What would both be if all eight were repaid?

**B3.** *(Conceptual)* Write "bagging", "boosting" or "both" for each statement.
a) Trees are trained one after another. b) Each tree gets its own bootstrap sample. c) Many trees vote or are added up. d) Too many trees can overfit. e) Mainly reduces variance.

**B4.** *(Python)* Train a decision tree with `max_depth=2` on `load("nepal_students")` to predict `dropped_out` from `attendance_pct` and `internal_marks`. Print the rules with `export_text`. Which students have the highest risk?

**B5.** *(Conceptual)* Does a decision tree need its features to be standardized? Explain why or why not.

## Intermediate: use and change the code

**I1.** *(Numerical)* Twelve loans: 5 defaulted and 7 were repaid. Seven had collateral, and one of those defaulted. Five had none, and four of those defaulted. Calculate the information gain of `collateral`.

**I2.** *(Numerical)* AdaBoost starts with 8 rows of equal weight. The first stump gets 2 rows wrong. Calculate the error, alpha and the new weights after they are divided by their sum.

**I3.** *(Python)* XGBoost accepts missing values. On `nepal_loans`, compare XGBoost with the gaps left in and with the gaps filled by the training median. Use 5-fold cross-validated ROC-AUC. Does it matter here?

**I4.** *(Python)* Train a random forest on `telco_churn` and draw the permutation importance on test data. Then remove `tenure` and repeat. What happens to `TotalCharges`, and why?

## Advanced: analyze and evaluate

**A1.** *(Python)* Repeat the bias-variance simulation from notebook 2 for single trees of depth 1 to 10. Plot bias squared, variance and their sum against depth. Which depth is best, and what changes if each training set has 600 rows and not 60?

**A2.** *(Algorithm selection)* For each scenario choose a single tree, random forest, gradient boosting or logistic regression. Give one reason and one risk.
a) A rural clinic wants a one-page paper guide for sending patients to a hospital. b) A bank has 5 million past transactions and wants the best possible ranking for fraud, with a team to maintain the model. c) A small lender must give each refused applicant clear reasons. d) A cooperative has 800 rows, no tuning experience, and wants a good first model today.

**A3.** *(Python and critical evaluation)* Train a random forest on `telco_churn`. Phone everyone with a predicted chance of at least 0.3. Compare senior citizens with other customers: share phoned, recall, and false positive rate. Is a difference in these numbers always unfair?

**A4.** *(Discussion, Master's level)* Grinsztajn, Oyallon and Varoquaux (2022) report that tree-based models still beat deep learning on typical medium-sized tables. In about 250 words, explain why trees might suit tables, and state two situations in which you would still consider a neural network. Refer to the evidence and to its limits.

## Independent challenge

**C1.** A trekking hotel wants to reduce losses from cancellations. Use `hotel_bookings` (synthetic) to build and compare at least four models from this week, with a baseline. Write a one-page memo to the owner that contains: one table, one chart, a recommended model, the rule or action you suggest, two risks, and one thing you would measure after launch.

*There is no single correct answer. The solutions notebook gives a marking checklist.*

## Exam-style short answers

**E1.** Explain how a decision tree chooses a split, using either entropy or Gini impurity. *(6 marks)*

**E2.** Compare bagging and boosting. Refer to bias and variance in your answer. *(6 marks)*

**E3.** "Our random forest shows that customer ID number is the third most important feature, so we must keep it." Critically evaluate this statement. *(5 marks)*
