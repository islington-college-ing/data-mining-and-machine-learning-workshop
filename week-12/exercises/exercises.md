# Week 12 exercises

[Week 12 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

These exercises mix all twelve weeks, as the examination does. Try each question before opening the solutions.

## Beginner: check the ideas

**B1.** *(Conceptual)* Name the CRISP-DM phase and the week of the module for each activity.
a) Removing two copies of the same customer. b) Choosing between K-Means and DBSCAN. c) Asking the hotel what an empty room costs. d) Drawing a precision-recall curve. e) Checking each month whether the inputs have changed.

**B2.** *(Algorithm selection)* Name a first method and a sensible measure for each question.
a) How much rice will this field produce? b) Which products are bought together? c) Is this X-ray normal? We have 300 labelled pictures. d) Which types of customers do we have? e) Which of these 5 million payments should a person check?

**B3.** *(Numerical)* A reminder costs Rs 25 and prevents a missed appointment in three cases out of ten. A missed appointment costs the clinic Rs 1,500. Calculate the break-even probability. A patient has a predicted risk of 8%. Do you send the reminder, and what is the expected gain?

**B4.** *(Conceptual)* Improve this research question: "Can AI help farmers in Nepal?"

**B5.** *(Conceptual)* Which of these columns may you use to predict, on the day of booking, whether a guest will cancel? Give a reason for each: deposit paid at booking; refund amount; town; number of calls made before the stay; month of the stay.

## Intermediate: use and change the code

**I1.** *(Python)* Use `nepal_loans`. Compare "approve everyone", a rule of your own with **one** column, and logistic regression, by total cost on a 25% test set. A missed default costs 5 and a wrong refusal costs 1. Choose any threshold with training data only.

**I2.** *(Python)* Run an ablation. Does PCA with 5, 10 or 20 components help a K-nearest-neighbours classifier on the breast cancer data (`load_breast_cancer`)? Use the same folds, and put every step inside the pipeline.

**I3.** *(Python)* In the worked capstone, staff can make only 50 calls. Compare four ways to choose them: random, highest probability, highest booking value, and highest expected gain. Report the net gain of each.

**I4.** *(Numerical)* Two models are compared with 10-fold cross-validation. The mean difference in ROC-AUC is 0.008 and the standard deviation of the differences is 0.012. Calculate the simple and the corrected standard error. Is the difference convincing? (With 9 degrees of freedom the critical value is 2.26.)

## Advanced: analyze and evaluate

**A1.** *(Python)* How much does one random split matter? Repeat the worked capstone's comparison between the model and "most expensive bookings" for 20 different train and test splits, with the same number of calls as the manager's rule. In how many splits does the model win? What should the report say?

**A2.** *(Critical evaluation)* A classmate writes: "We combined PCA, K-Means, SMOTE and a neural network, and reached 97% accuracy in detecting fraud. This proves that our hybrid approach is better than traditional methods." In their data 3% of the payments are fraud. List the questions you would ask, and say what the 97% shows.

**A3.** *(Risk)* A cooperative wants an application that tells farmers whether to plant maize next month. Name one commercial, one ethical, one technical and one legal risk. For each, give an action and a measurable sign that something is wrong.

**A4.** *(Discussion, Master's level)* "A model that improves a decision by 2% but that nobody understands should not be used in the public sector." In about 250 words, take a position. Use one idea from Week 8, one from Week 11 and at least one published source.

## Independent challenge

**C1.** Complete a small capstone in one week. Use the [template](../notebooks/01_capstone_template.ipynb) with a dataset from the [catalogue](../../docs/dataset-catalog.md) that this module did **not** use for your question. Hand in the notebook, one screen of an application and a one-page summary. Include one idea that you tested and that did not help.

*There is no single correct answer. The solutions notebook gives a checklist. This is practice, not a coursework submission.*

## Exam-style short answers

**E1.** Explain why the CRISP-DM process contains loops. Give one example in which the evaluation phase sends a project back to business understanding. *(5 marks)*

**E2.** A telecom company wants to predict which customers will leave. It has 7,000 customers, 27% of whom left. Recommend a method, an evaluation measure and a way to choose the threshold, and justify each. *(8 marks)*

**E3.** Distinguish between predicting an outcome and measuring the effect of an action. Why does this matter for a company that phones its customers? *(5 marks)*
