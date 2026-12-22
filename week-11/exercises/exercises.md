# Week 11 exercises

[Week 11 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

Try each question before opening the solutions. Python questions can be done in a copy of any notebook from this week.

## Beginner: check the ideas

**B1.** *(Conceptual)* Match each question with the best tool: permutation importance, partial dependence, SHAP, population stability index, recall@5.
a) Why was **this** applicant refused? b) Does risk rise steadily with loan length? c) Which columns could we drop without losing much? d) Has the age of our customers changed since we trained the model? e) Do our suggestions contain the products people like?

**B2.** *(Numerical)* A model has two features, A and B. With nothing known it predicts 40. With only A known it predicts 55. With only B known it predicts 50. With both known it predicts 75. Calculate the Shapley value of A and of B, and check that they add up.

**B3.** *(Numerical)* A bank approves 60 of 100 applicants in group X and 30 of 60 in group Y. Among those who would have repaid, it approves 54 of 80 in X and 27 of 40 in Y. Calculate the demographic parity gap and the equal opportunity gap. Which measure says that the bank is fair?

**B4.** *(Numerical)* Checking a machine costs Rs 30,000 on every alarm. Missing a failure costs Rs 12 lakh more than repairing it in time. Above what predicted risk should you check? A machine has a risk of 4%. What do you do?

**B5.** *(Python)* Use `load_breast_cancer` from scikit-learn, which is **real** data. Train a logistic regression with scaling. How many cancers does it miss on a 30% test set at a threshold of 0.5? How many at 0.1, and how many healthy people are then called back?

## Intermediate: use and change the code

**I1.** *(Python)* In the German credit data, add an exact copy of the column `checking_balance` and train the forest again. What happens to the permutation importance of the original column? Explain why.

**I2.** *(Numerical and Python)* A matrix factorization model has $\mu = 3.2$, $b_u = 0.3$, $b_i = -0.5$, $p_u = [0.6, 1.0]$ and $q_i = [0.5, -0.2]$. Predict the rating. The true rating is 2. Do one SGD update of $b_u$ and $p_u$ with $\eta = 0.1$ and $\lambda = 0.02$. Check with NumPy.

**I3.** *(Python)* How many labelled fraud cases do you need before a supervised model beats Isolation Forest on `wallet_transactions`? Give logistic regression only 2, 5, 10, 20, 50 and 100 of the training frauds and compare average precision.

**I4.** *(Code review)* An assistant produced the code below for the churn data. It runs. Find at least four problems, and say which one most damages the reported number.

```python
df = pd.get_dummies(load("telco_churn").fillna(0))
df["Churn"] = df.pop("Churn_Yes")
X, y = df.drop(columns="Churn"), df["Churn"]
X = StandardScaler().fit_transform(X)
model = RandomForestClassifier().fit(X, y)
print("Accuracy:", model.score(X, y))
```

## Advanced: analyze and evaluate

**A1.** *(Python and theory)* Chouldechova (2017) uses the identity $\text{FPR} = \frac{p}{1-p}\cdot\frac{1-\text{PPV}}{\text{PPV}}\cdot(1-\text{FNR})$, where $p$ is the group's true rate of the bad outcome and PPV is precision. Check it on the two age groups in notebook 1. Then assume that both groups have PPV = 0.6 and FNR = 0.4. Calculate the FPR for a group with $p = 0.27$ and for one with $p = 0.42$. What does this prove?

**A2.** *(Critical evaluation)* A vendor writes: "Our AutoML credit engine is fair, because it does not use gender or ethnicity, and it is transparent, because every decision comes with a SHAP chart." Evaluate each claim. List the evidence that you would demand before signing.

**A3.** *(Algorithm selection)* For each scenario choose an approach, name the baseline, the main measure and one risk.
a) A museum wants to sort 40,000 scanned photographs into six topics and has labelled 150. b) A power company has five years of turbine data and only three recorded failures. c) A new online shop with 200 customers wants "people like you also bought". d) A hospital wants a risk score that doctors must be able to challenge.

**A4.** *(Discussion, Master's level)* Rudin (2019) argues that we should stop explaining black boxes for high-stakes decisions and use interpretable models instead. In about 250 words, take a position for one real setting in Nepal. Use one result from this week's notebooks and at least one other source.

## Independent challenge

**C1.** Audit a model like a professional. Train any classifier on `nepal_loans` (synthetic). Then write a one-page **model card** with: purpose and users, data and its limits, performance with an interval, results for each province with the number of people, the three most important features, a cost-based threshold with your assumed costs, uses that are **not** allowed, and a monitoring plan. One chart is allowed.

*There is no single correct answer. The solutions notebook gives an example and a marking checklist.*

## Exam-style short answers

**E1.** Distinguish between an interpretable model and a post-hoc explanation. Give one example of each. *(4 marks)*

**E2.** Explain transfer learning, and describe when it is likely to help and when it may harm. *(6 marks)*

**E3.** "We removed gender from the data, so our model cannot discriminate." Critically evaluate this claim. *(5 marks)*
