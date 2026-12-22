# Week 8 exercises

[Week 8 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

Try each question before opening the solutions. Python questions can be done in a copy of any of this week's notebooks.

## Beginner: check the ideas

**B1.** *(Numerical)* A test for a disease gives these results for 200 patients: 18 true positives, 6 false negatives, 12 false positives and 164 true negatives. Calculate accuracy, precision, recall, specificity and F1. What accuracy would "always healthy" have?

**B2.** *(Conceptual)* Which mistake is worse, a false positive or a false negative? Name the measure you would watch most.
a) Screening for cancer. b) Moving email to the spam folder. c) Blocking a wallet payment as fraud.

**B3.** *(Numerical)* Actual values are 10, 12, 20 and 30. Predictions are 12, 11, 20 and 26. Calculate MAE, MSE, RMSE and R-squared.

**B4.** *(Python)* Sort `wallet_transactions` by `is_fraud`. Count the frauds in each of 5 test folds with `KFold(5)` and with `StratifiedKFold(5)`. What would happen to the recall in each fold?

**B5.** *(Conceptual)* True or false? Correct the false ones.
a) A model with a higher AUC is better at every threshold. b) R-squared can be negative on test data. c) In scikit-learn's `SVC`, a larger `C` means stronger regularization. d) Lasso can set weights to exactly 0. e) `best_score_` from a grid search is a fair estimate for new data.

## Intermediate: use and change the code

**I1.** *(Numerical)* Three frauds have scores 0.9, 0.6 and 0.4. Four honest payments have scores 0.7, 0.5, 0.4 and 0.2. Calculate the AUC by counting pairs. Remember the tie.

**I2.** *(Python)* On `german_credit`, assume that a missed default costs five times as much as a refused good customer. Calculate the best threshold from the formula. Compare the cost at that threshold with the cost at 0.5, using out-of-fold predictions from `cross_val_predict`.

**I3.** *(Numerical)* For one centred feature, $\sum x_i y_i = 30$ and $\sum x_i^2 = 15$. Calculate the OLS weight, and the ridge and lasso weights for $\lambda = 15$, $45$ and $60$.

**I4.** *(Python)* A student copies the default rows of `german_credit` until both classes have the same size, and **then** runs 5-fold cross-validation with a random forest. The AUC jumps. Reproduce the result, explain it, and show the correct way.

## Advanced: analyze and evaluate

**A1.** *(Python and critical evaluation)* On `german_credit`, get out-of-fold predictions from logistic regression. Flag an applicant when the predicted chance of default is at least 0.3. Compare recall and false positive rate for applicants aged 25 or under with older applicants. Add 95% bootstrap intervals. What can you conclude, and what can you not?

**A2.** *(Critical evaluation)* A start-up reports: "Our fraud model reaches 99.2% accuracy and an AUC of 0.97. We tested 2,000 settings and kept the one with the best result on the test set of 400 payments, which contains 6 frauds." List five problems and say how to fix each one.

**A3.** *(Method selection)* Choose a validation method for each case and give a reason.
a) 5 million card payments from last year, model used next year. b) 90 patients, 12 candidate models. c) 3,000 X-ray images from 400 patients. d) Weekly electricity demand for ten years. e) 2,000 loans, 3% default.

**A4.** *(Discussion, Master's level)* Should a Master's dissertation that tunes its models be required to use nested cross-validation? Argue your position in about 250 words. Use Cawley and Talbot (2010) and at least one counter-argument.

## Independent challenge

**C1.** Take a model that you built in any earlier week. Write a one-page **evaluation plan and report** for it: the decision it supports, the costs of each mistake (say which figures are assumptions), the main measure and why, the validation method and why, the result with an interval, a fair comparison with a baseline and one other model, one check on a subgroup, and a recommendation to use it or not.

*There is no single correct answer. The solutions notebook gives a marking checklist.*

## Exam-style short answers

**E1.** A fraud model flags 50 payments. Of these, 20 are fraud. There were 25 frauds in total. Calculate precision, recall and F1, and say in one sentence what each of the first two means for the company. *(6 marks)*

**E2.** Explain K-fold cross-validation. Give one advantage over a single holdout split, and one situation in which ordinary K-fold is wrong. *(6 marks)*

**E3.** Compare L1 and L2 regularization. Include the effect on the weights and one suitable use for each. *(5 marks)*
