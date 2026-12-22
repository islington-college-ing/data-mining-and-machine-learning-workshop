# Week 3 exercises

[Week 3 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

Try each question before opening the solutions. Python questions can be done in a copy of any of the notebooks.

## Beginner: check the ideas

**B1.** Choose linear regression, polynomial regression, binary logistic regression or softmax regression for each task. Give one reason.
a) Will a hotel booking be cancelled? b) What price will a house sell for? c) Which of four ticket types will a passenger buy? d) How does crop yield change with temperature, when both cold and heat are harmful?

**B2.** *(Numerical)* A model says price = 12 + 42 × land, with price in lakh and land in aana, learned from plots of 2 to 6 aana. a) Predict the price for 4.5 aana. b) A plot of 4.5 aana sold for 210 lakh. What is the residual, and what does its sign mean? c) Should you use the model for 50 aana?

**B3.** *(Numerical)* Four predictions have the errors 2, -3, 5 and -4. Calculate MAE, MSE and RMSE. Then change the 5 to 15 and calculate them again. Which measure reacts more, and when would you want that?

**B4.** *(Numerical)* A churn model gives TP = 30, FP = 20, FN = 10 and TN = 140. Calculate accuracy, precision and recall. What accuracy would "nobody leaves" give?

**B5.** *(Python)* Use `nepal_students`. Predict `final_score` from `attendance_pct` alone, and compare with a baseline using MAE and $R^2$ on a 20% test set. Write the equation of the line, and explain the slope in one sentence.

## Intermediate: use and change the code

**I1.** *(Numerical and Python)* For $x = [1, 2, 3, 4]$ and $y = [3, 5, 6, 10]$, find the least squares line by hand. Calculate $R^2$. Check both with NumPy, using the normal equation.

**I2.** *(Numerical)* For the two points $(1, 2)$ and $(2, 4)$, do two steps of gradient descent on the mean squared error, from $w=0$ and $b=0$ with $\eta=0.1$. Report the cost before the first step and after each step.

**I3.** *(Numerical)* A churn model has the score $z = -1 + 1.2 \times \text{monthly contract} - 0.4 \times \text{years as a customer}$. For a customer with a monthly contract and two years, calculate the probability of leaving, the odds, and the log loss if the customer does leave. What does each extra year do to the odds?

**I4.** *(Python)* In `nepal_students`, `final_score` was made with planted weights: 0.55 for internal marks, 0.20 for attendance and 0.45 for study hours. Fit a multiple regression with these three features plus `commute_minutes`, and handle the missing values. Are the planted weights recovered? Draw a residual plot and comment on it.

## Advanced: analyze and evaluate

**A1.** *(Python)* The **variance inflation factor** of feature $j$ is $VIF_j = 1/(1-R_j^2)$, where $R_j^2$ comes from predicting feature $j$ from all the other features. Calculate it for the six numeric features of `kathmandu_property`. Values above about 5 are often seen as a warning. Which features are involved, and does it matter if you only want predictions?

**A2.** *(Python and critical evaluation)* **The bank sees only approved loans.** In `nepal_loans`, pretend an old rule approved only applicants with no late payments and a payment-to-income ratio below 0.8. Train a logistic regression on approved applicants in the training part. Report ROC-AUC (i) on approved applicants in the test part and (ii) on everyone in the test part. Compare it with a model trained on everyone. Then compare the average predicted risk with the true default rate, first for all refused applicants, and then separately for those refused because of late payments and those refused because of high payments. What would the bank believe, and what is true?

**A3.** *(Critical evaluation)* A property website reports: "Our regression has $R^2 = 0.97$ on 40 sales with 25 features. The coefficient for bedrooms is negative, so buyers dislike bedrooms." Find at least four problems, and say how you would check each one.

**A4.** *(Discussion, Master's level)* Lessmann et al. (2015) found that several methods beat logistic regression in credit scoring. Rudin (2019) argues that high-stakes decisions should use interpretable models. In about 250 words, advise a bank that must choose. Refer to both papers and to your own results from notebook 3.

## Independent challenge

**C1.** Choose a dataset from the [catalogue](../../docs/dataset-catalog.md) with a target column that this week did not use, for example `hotel_bookings`, `hydropower_sensors` or `nepal_energy`. Build a regression or a classification model from this week. Your report must include a baseline, a pipeline with no leakage, the right measures for the target, at least one diagnostic plot, three interpreted coefficients, and one decision that you would **not** make with this model.

*There is no single correct answer. The solutions notebook gives a marking checklist.*

## Exam-style short answers

**E1.** Explain why log loss is used for logistic regression and not accuracy, with a numerical example. *(5 marks)*

**E2.** Describe gradient descent. Explain what happens when the learning rate is too small and when it is too large. *(6 marks)*

**E3.** A logistic regression for loan default gives an odds ratio of 2.1 for each late payment, and test accuracy of 78%. The bank's manager says: "So one late payment doubles the chance of default, and we will be right 78% of the time." Critically evaluate both statements. *(6 marks)*
