# Practice questions

[Course home](../README.md) · [Assessment guide](../docs/assessment-guide.md) · [Formula reference](formula-reference.md)

Each week's exercises already have three exam-style questions with answers. This page adds questions that **mix** weeks, and one full practice paper.

> The practice paper is our own. Its format and marks are for training only and do not predict the real examination.

**On this page:** [Quick questions](#quick-questions) · [Choose the algorithm](#choose-the-algorithm) · [Numerical problems](#numerical-problems) · [Critical evaluation](#critical-evaluation) · [Practice paper](#practice-paper) · [Answers](#answers)

## Quick questions

1. What is the difference between a parameter and a hyperparameter?
2. Why must a scaler be fitted on training data only?
3. Name two algorithms that need scaled features and two that do not.
4. Why is logistic regression used for classification although its name says regression?
5. What does a lift of 1 mean?
6. When does accuracy mislead?
7. How do bagging and boosting differ?
8. What does PCA keep, and what might it throw away?
9. Why do CNNs need fewer weights than dense networks for images?
10. What is the difference between interpretability and accuracy, and must we always choose?

## Choose the algorithm

For each scenario name a first model, a stronger alternative, a measure, and one risk.

**S1.** A cooperative wants to predict maize yield from rainfall, temperature and fertilizer for 900 plots.

**S2.** A wallet company has 5 million payments, of which 0.1% are labelled as fraud. Each alert costs a phone call.

**S3.** A museum wants to group visitors using age, spending and visit length. There are no labels.

**S4.** A clinic has 400 labelled X-ray images and wants to detect pneumonia.

**S5.** A lender must give every refused applicant a reason.

**S6.** A supermarket wants to know which products to place together.

## Numerical problems

**N1. Evaluation.** A model tests 1,000 people: TP = 48, FN = 12, FP = 32, TN = 908. Calculate accuracy, precision, recall, F1 and specificity. Compare accuracy with a sensible baseline.

**N2. Decision tree.** A node has 10 "yes" and 10 "no". A split gives a left child with 8 yes and 2 no, and a right child with 2 yes and 8 no. Calculate the information gain and the decrease in Gini impurity.

**N3. Neuron.** Inputs $x = (2, 1)$, weights $w = (0.5, -1)$, bias $b = 0.5$, sigmoid activation. Find the output. If the true label is 1, find the log loss.

**N4. Gradient descent.** The model is $\hat{y} = wx$ with cost $J = \frac{1}{n}\sum(\hat{y}-y)^2$. The data is (1, 3) and (2, 5). Start at $w = 1$ with a learning rate of 0.1. Do one step.

**N5. K-Means.** Points 2, 4, 10, 12, 20. Start with centroids at 2 and 10. Run until nothing changes. Report the final centroids and inertia. What would you expect with three clusters?

**N6. Association rules.** Of 1,000 receipts, 200 contain bread, 300 contain butter and 120 contain both. Find the support, confidence and lift of bread ⇒ butter. Interpret them.

**N7. CNN.** A 32 x 32 greyscale image passes through 16 filters of size 5 x 5 with stride 1 and no padding, then 2 x 2 max pooling. Give the output size after each step and the number of parameters in the convolution.

**N8. PCA.** A covariance matrix has eigenvalues 4 and 1. How much variance does the first component explain? Would you drop the second?

## Critical evaluation

**C1.** "Our model scores 0.95 AUC in cross-validation." You learn that the 20 best features were chosen on the full dataset first. What is wrong, and what would you do?

**C2.** A segmentation report says "K-Means found the five types of Nepali shopper". Criticize this sentence.

**C3.** A bank removes gender from its data and says the model is now fair. Do you agree?

**C4.** A team replaces a logistic regression (AUC 0.842) with XGBoost (AUC 0.848). Should they?

**C5.** A start-up wants to use a large language model to write its data-cleaning code. Advise them.

---

## Practice paper

**Time: 2 hours. 100 marks. Answer all of Section A and any three questions from Section B.**

### Section A (40 marks)

**A1.** Draw and label the CRISP-DM process. Explain why it contains loops. *(8)*

**A2.** Explain the bias-variance trade-off with an example, and say how a random forest changes it. *(8)*

**A3.** Calculate precision, recall and F1 for TP = 30, FP = 20, FN = 10, TN = 140. Which matters most for a cancer screening test, and why? *(8)*

**A4.** Describe the steps of Apriori and explain the property that makes it efficient. *(8)*

**A5.** Explain what an activation function does, and why a network with only linear activations is no better than a linear model. *(8)*

### Section B (60 marks, choose three)

**B1. Hotel bookings.** A hotel group has 50,000 past bookings with lead time, price, channel, deposit type and whether the guest cancelled. It wants to phone the guests who are most likely to cancel.
a) State the task type, target and two likely leakage risks. *(5)*
b) Recommend a baseline and one stronger model, with reasons. *(6)*
c) Explain how you would choose the threshold, given that a call costs Rs 50 and an empty room costs Rs 3,000. *(5)*
d) Discuss one ethical and one commercial risk. *(4)*

**B2. Clustering.** a) Run K-Means by hand on (1, 1), (1, 2), (5, 5), (6, 5), starting with centroids (1, 1) and (5, 5). *(7)* b) Explain two ways to choose the number of clusters and a weakness of each. *(6)* c) Compare K-Means and DBSCAN on shape, noise and settings. *(7)*

**B3. Deep learning.** a) Explain convolution and pooling, and calculate the output size for a 28 x 28 input with a 3 x 3 filter, stride 1, no padding, then 2 x 2 pooling. *(7)* b) Your training accuracy is 99% and validation accuracy is 78%. Diagnose the problem and describe three remedies. *(7)* c) Only 300 labelled images are available. Recommend an approach and justify it. *(6)*

**B4. Responsible use.** A college plans to use a model to decide which applicants to admit. a) Explain how bias can enter at three points of the process. *(6)* b) Describe two fairness measures and why they can conflict. *(7)* c) Recommend whether the college should go ahead, and under which conditions. *(7)*

---

## Answers

<details>
<summary><b>Quick questions</b></summary>

1. The model learns parameters, such as weights. You choose hyperparameters, such as tree depth, before training.
2. Otherwise the mean and spread of the test rows leak into training, and the test is no longer fair.
3. Need scaling: K-nearest neighbours, K-Means, SVM, neural networks. Do not: decision trees, random forests, boosted trees.
4. It fits a linear regression to the **log-odds**, then turns the result into a probability.
5. The items appear together exactly as often as chance would give. The rule adds no information.
6. When one class is rare, or when the two kinds of mistake have different costs.
7. Bagging trains models side by side on random samples and averages them, which reduces variance. Boosting trains them one after another on what is still wrong, which mainly reduces bias.
8. It keeps the directions with the most variance. It may throw away a low-variance direction that separates the classes.
9. The same small filter is reused at every position, so weights are shared.
10. Interpretability is how well a person can follow the model. We do not always have to choose: on many tables a simple model scores almost as well. Test this before you accept a black box.

</details>

<details>
<summary><b>Choose the algorithm</b></summary>

**S1.** Regression. Linear regression with a squared fertilizer term first, then a random forest or boosting. RMSE in tonnes per hectare. Risk: next year's weather may be unlike the training years.

**S2.** Rare-class classification. Logistic regression with class weights, then boosted trees. Precision among the number of alerts the staff can call. Risk: fraudsters change their behaviour. Split by time.

**S3.** Clustering. K-Means on standardized features, then compare with hierarchical clustering. Silhouette and stability, and whether staff find the groups useful. Risk: treating invented groups as real types of people.

**S4.** Image classification with few labels. Transfer learning, with simple image features and logistic regression as a baseline. Recall at an agreed specificity. Risk: the model learns the hospital's X-ray machine and not the disease.

**S5.** Classification that must be explained. Logistic regression or a small tree, compared with boosting to see what is given up. AUC and cost. Risk: reasons that are true of the model but unfair to the person.

**S6.** Association rules with FP-Growth, ranked by lift, with a minimum support. Check on later receipts. Risk: rules that only repeat existing shelf layouts or promotions.

</details>

<details>
<summary><b>Numerical problems</b></summary>

**N1.** Accuracy $= (48+908)/1000 = 0.956$. Precision $= 48/80 = 0.60$. Recall $= 48/60 = 0.80$. F1 $= 2(0.6)(0.8)/1.4 = 0.686$. Specificity $= 908/940 = 0.966$. Always saying "negative" scores 0.94, so the accuracy of 0.956 is a small gain. Recall and precision tell the real story: the model finds 4 in 5 cases, and 2 in 5 alarms are false.

**N2.** Parent entropy = 1. Each child: $-0.8\log_2 0.8 - 0.2\log_2 0.2 = 0.722$. Gain $= 1 - 0.722 = 0.278$. Parent Gini = 0.5, each child $1 - 0.64 - 0.04 = 0.32$, so the decrease is $0.18$.

**N3.** $z = 0.5(2) - 1(1) + 0.5 = 0.5$. Output $= 1/(1+e^{-0.5}) = 0.622$. Loss $= -\ln 0.622 = 0.474$.

**N4.** Predictions are 1 and 2, so the errors are $-2$ and $-3$. The slope is $\frac{2}{2}[(-2)(1) + (-3)(2)] = -8$. New $w = 1 - 0.1(-8) = 1.8$. The cost falls from $(4+9)/2 = 6.5$ to $(1.44+1.96)/2 = 1.7$.

**N5.** Round 1: {2, 4} and {10, 12, 20}, so the centroids move to 3 and 14. Round 2: 10 is 7 from centroid 3 and 4 from centroid 14, so nothing changes. Final centroids: 3 and 14. Inertia $= (1+1) + (16+4+36) = 58$. With three clusters, 20 would probably stand alone: {2, 4}, {10, 12}, {20} has inertia 4.

**N6.** Support $= 120/1000 = 0.12$. Confidence $= 120/200 = 0.60$. Lift $= 0.60/0.30 = 2.0$. Shoppers who buy bread are twice as likely as average to buy butter. This does not show that discounting bread would sell more butter.

**N7.** After the convolution: $32 - 5 + 1 = 28$, so 28 x 28 x 16. After pooling: 14 x 14 x 16. Parameters: $(5 \times 5 \times 1 + 1) \times 16 = 416$.

**N8.** $4/(4+1) = 80\%$. Whether to drop the second depends on the purpose. For a picture or compression, perhaps. For prediction, compare model scores with and without it, because the small component may separate the classes.

</details>

<details>
<summary><b>Critical evaluation: points to make</b></summary>

**C1.** Choosing features on the full dataset leaks the validation labels into training, so 0.95 is too high. Put the selection inside the pipeline so that it is repeated in each fold, then report the new score. With many features and few rows, even pure noise can look good this way (Week 9 shows it).

**C2.** K-Means always returns as many groups as you ask for, so it did not "find" five types. The result depends on the features, scaling and starting points. The sample may not represent Nepali shoppers. A better sentence: "We divided our loyalty-card customers into five groups that were stable across repeated runs and useful for planning."

**C3.** No. Other columns can stand in for gender, such as occupation. Past decisions in the labels may already be biased. Removing the column also makes unfairness harder to measure. Test error rates by group, then discuss which fairness goal fits.

**C4.** Not on this evidence. The gain is 0.006 and may be smaller than the spread between folds. Ask for a paired comparison on the same folds, the business value of the gain, and the cost in explanation, speed and maintenance. A tie goes to the simpler model.

**C5.** It can save time, but read and test every line. Do not paste customer data into an outside service. Watch for invented package names, silent row loss and leakage. Keep tests with known answers, and record what was generated.

</details>

<details>
<summary><b>Practice paper: outline answers</b></summary>

**A1.** Six phases: business understanding, data understanding, data preparation, modelling, evaluation, deployment (3). A correct diagram with arrows (2). Loops exist because later phases reveal problems in earlier ones: poor data may change the question, and a weak model may need new features. Give an example (3).

**A2.** Bias is error from being too simple. Variance is error from being too sensitive to the sample (3). Example: a depth-1 tree against an unlimited tree (2). A random forest averages many deep trees, so bias stays low and variance falls. Random columns make the trees less alike, which helps further (3).

**A3.** Precision $30/50 = 0.60$, recall $30/40 = 0.75$, F1 $= 2(0.45)/1.35 = 0.667$ (5). For screening, recall usually matters most, because a missed cancer can be fatal while a false alarm leads to another test. False alarms still cause worry and cost, so precision cannot be ignored (3).

**A4.** Count single items and keep the frequent ones. Join them into pairs, prune, count, keep. Repeat with larger sets until none is left. Then form rules and keep those that pass the confidence and lift limits (5). Property: every subset of a frequent itemset is frequent, so a set with an infrequent subset can be skipped without counting (3).

**A5.** It bends the output of each neuron (3). Two linear layers give $W_2(W_1x) = (W_2W_1)x$, which is one linear layer (3). With a non-linear activation, layers can build curved boundaries such as XOR (2).

**B1.** a) Binary classification; target: cancelled. Leakage: columns filled in after the booking, such as a final status or refund, and rows from the same guest or group in both parts. b) Logistic regression as a clear baseline that gives probabilities; gradient boosting for interactions such as deposit with lead time. Always include "nobody cancels". c) Call when the expected saving is above the cost: $p \times 3000 \times (\text{share of calls that save the booking}) \gt 50$. If one call in five works, $p \gt 50/600 = 0.083$. State the assumption and check it. Limit by how many calls staff can make. d) Ethical: some guest groups may be called more often. Commercial: calls may annoy loyal guests, or remind them to cancel.

**B2.** a) Assign: {(1, 1), (1, 2)} and {(5, 5), (6, 5)}. New centroids: (1, 1.5) and (5.5, 5). Reassign: no change. Inertia $= 0.25 + 0.25 + 0.25 + 0.25 = 1$. b) Elbow: easy to see, but the bend is often unclear. Silhouette: gives a number, but it favours round clusters. c) K-Means: round, similar sizes, every point is forced into a cluster, needs k. DBSCAN: any shape, marks noise, needs `eps` and `min_samples`, struggles with uneven density.

**B3.** a) Convolution slides a small filter and records how well each patch matches. Pooling keeps the strongest response in each area. Output: $28 - 3 + 1 = 26$, then 13 x 13. b) Overfitting. Remedies: more data or augmentation, dropout, L2, early stopping, a smaller network. Explain three. c) Transfer learning: reuse the early layers of a pretrained network, freeze them, and train a new final layer. Early features such as edges are general, and few weights need training. Compare with a simple baseline, and check that the original images are similar enough.

**B4.** a) Past admissions as labels, missing groups in the data, features that stand in for background, thresholds, and how staff use the score. Any three, explained. b) Equal selection rates between groups, and equal true positive rates. If the groups differ in their base rates, both cannot usually hold with useful predictions. Give an example. c) A strong answer recommends **not** letting the model decide alone. It might support staff, with reasons shown, human review, testing by group each year, an appeal route and a clear legal basis. A reasoned "no" also earns full marks.

</details>
