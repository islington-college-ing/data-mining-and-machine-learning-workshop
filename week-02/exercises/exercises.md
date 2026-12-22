# Week 2 exercises

[Week 2 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

Try each question before opening the solutions. Python questions can be done in a copy of either notebook.

## Beginner: check the ideas

**B1.** Name the CRISP-DM phase for each activity.
a) Counting how many ages are impossible. b) Agreeing that one missed default costs five times as much as one refused good customer. c) Fitting a logistic regression. d) Replacing "KTM" with "Kathmandu". e) Checking the refusal rate for each customer group. f) Reporting every month how the inputs have changed.

**B2.** Label each case as MCAR, MAR or MNAR, and give your reason.
a) A sensor lost power for two hours because of a storm in another district, unrelated to its readings. b) Patients with severe depression skip the mood question. c) Older customers skip the email box, and age is recorded.

**B3.** *(Numerical)* For the values 10, 20, 30 and 60, calculate the min-max value and the z-score of 30. Divide by $n$ in the standard deviation.

**B4.** Choose one-hot or ordinal encoding for each column, and say why: province; education level (school, bachelor, master); payment method; pain rated low, medium or high.

**B5.** *(Python)* Load `california_housing`. Which column has gaps, and how many? Fill them with the median. How much do the mean and the standard deviation of the column change?

## Intermediate: use and change the code

**I1.** *(Numerical and Python)* Seven delivery times in days are 12, 14, 15, 15, 16, 18 and 40. Find $Q_1$, $Q_3$, the IQR and both limits. Which value is flagged? Check with NumPy, and explain why another program may give slightly different quartiles.

**I2.** *(Python)* Build a complete preprocessing pipeline for `hotel_bookings`. Encode `deposit` in its real order, one-hot encode the other text columns and scale the numbers. Compare logistic regression with a baseline, using 5-fold ROC-AUC.

**I3.** *(Python)* Write your own class `MyOneHot` with `fit` and `transform`. A category that was not seen in training must give a row of zeros. Test it against `OneHotEncoder(handle_unknown="ignore")`.

**I4.** *(Algorithm selection)* Choose an imputation, a scaling and an encoding method for each case. Give one reason for each choice.
a) KNN on 2,000 patients, with ages and blood pressures and a few extreme readings. b) A decision tree on sales data with 30 text columns. c) Logistic regression for loans, where refusing to state income may itself be a warning sign.

## Advanced: analyze and evaluate

**A1.** *(Python)* The **population stability index (PSI)** is a common way to measure drift in credit scoring. Split the training values into ten equal-sized bands. If $e_j$ is the share of training rows in band $j$ and $a_j$ is the share of new rows, then

$$PSI = \sum_j (a_j - e_j)\ln\frac{a_j}{e_j}$$

Write `psi(old, new)`. Use it on `emi_to_income` for (i) two random halves of the loan data, and (ii) one half against the other after all incomes fall by a quarter. Interpret both numbers.

**A2.** *(Critical evaluation)* A student writes: "I filled missing values with the mean of the whole table, removed all outliers from the whole table, selected the ten features most correlated with the target, then split 80/20. My accuracy was 96%, so the model is ready to deploy." List every problem, and put the steps in a correct order.

**A3.** *(Python and discussion)* In the loan data, imagine that applicants hide bad history: when `late_payments_2y` is above zero, it is blank 70% of the time. Create this. Compare median imputation with and without a missing indicator, using 5-fold ROC-AUC. Then explain what would happen to the model once applicants learn how it works.

**A4.** *(Discussion, Master's level)* CRISP-DM was published in 2000. In about 250 words, argue whether it is still a suitable process for machine learning projects today. Mention at least two things it covers poorly, and support your view with at least one source.

## Independent challenge

**C1.** Take any dataset from the [catalogue](../../docs/dataset-catalog.md) that has a target column. Complete phases 1 to 3 of CRISP-DM as a two-page report with code: the decision supported, costs and success criteria; a data quality report with at least four rules written from common sense; and a tested pipeline. End with one paragraph on what would make you go back a phase.

*There is no single correct answer. The solutions notebook gives a marking checklist.*

## Exam-style short answers

**E1.** Describe the six phases of CRISP-DM, and explain with an example why the process is iterative. *(8 marks)*

**E2.** Compare normalization and standardization. When would you choose each? *(5 marks)*

**E3.** "We scaled the data first and then split it, but the score hardly changed, so data leakage is not a real problem." Critically evaluate this statement. *(6 marks)*
