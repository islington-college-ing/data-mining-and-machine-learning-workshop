# Week 9 exercises

[Week 9 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

Try each question before opening the solutions. Python questions can be done in a copy of any notebook from this week.

## Beginner: check the ideas

**B1.** For each action, say whether it is feature **selection**, feature **extraction** or feature **engineering**.
a) Keep the 20 genes with the highest F score. b) Replace 784 pixels with 30 principal components. c) Add "loan payment divided by income". d) Use an L1 penalty and drop the columns with zero weight. e) Turn a date into "days before Dashain".

**B2.** *(Numerical)* The eigenvalues of a covariance matrix are 5, 3, 1.5 and 0.5. What share of the variance does each component keep? How many components keep at least 90%?

**B3.** *(Numerical)* The mean of a dataset is (10, 20), and the first component is (0.6, 0.8). Project the point (14, 23) onto it. Rebuild the point from this one number. How far is the rebuilt point from the original?

**B4.** *(Python)* Run PCA on the numeric columns of `nepal_students` (synthetic), without the two targets. Drop rows with gaps and standardize first. Draw the scree plot. What does the first component seem to measure?

**B5.** True or false, with one reason each: a) Two islands that are far apart on a t-SNE map are very different in the original data. b) Running t-SNE again with another seed can move the islands. c) A larger island contains more varied points. d) t-SNE can place a new customer on an existing map.

## Intermediate: use and change the code

**I1.** *(Numerical)* A covariance matrix is $\begin{pmatrix} 6 & 2 \\ 2 & 3 \end{pmatrix}$. Find both eigenvalues, the first eigenvector and the share of variance it keeps. Check with NumPy.

**I2.** *(Python)* Run PCA on the numeric columns of `kathmandu_property`, without the price, once on raw values and once on standardized values. Compare the loadings of the first component. Which result would you report, and why?

**I3.** *(Numerical)* Three short reviews are: "good room", "good view good food" and "bad room". Calculate the TF-IDF weight of "good" and "food" in the second review with the formula in the notes (no length scaling). Check with scikit-learn.

**I4.** *(Method selection)* Choose a method for each case and give one risk.
a) A bank must explain each of at most 15 inputs to a regulator. b) 5,000 product photos must be compared quickly on a phone. c) A researcher wants to look for groups in 20,000 gene readings from 300 cells. d) A shop has 12 useful columns and 50,000 rows, and its model is already fast.

## Advanced: analyze and evaluate

**A1.** *(Python and critical evaluation)* Take the 1,000 digits from notebook 2. Run K-Means with $k = 10$ on three versions: 50 PCA components, 2 PCA components and the t-SNE map. Compare each with the true digits using ARI (Week 6). Then do the same for 1,000 rows of random noise with 50 columns, looking only at the silhouette score. What is the danger of clustering on a t-SNE map?

**A2.** *(Python)* How **stable** is feature selection? Draw 20 random samples of 60 rows from the gene data. In each, select the top 20 genes by F score. Count how often each gene is chosen. How many genes are chosen at least half of the time? What does this mean for a paper that prints one list of "the 20 key genes"?

**A3.** *(Critical evaluation)* A start-up claims: "Our blood test detects the illness with 97% accuracy. From 18,000 genes measured in 64 people, we selected the 12 best and confirmed them with 10-fold cross-validation. The t-SNE plot shows two clear clusters." List five questions or problems. Say what study you would want to see.

**A4.** *(Discussion, Master's level)* Chari and Pachter (2023) argue that two-dimensional maps of single-cell data distort it so much that they can do more harm than good. In about 250 words, discuss whether journals and companies should stop using t-SNE figures. Consider exploration, communication and evidence separately.

## Independent challenge

**C1.** Use `load("german_credit")` (real data) to predict `default`. Build a pipeline that (1) creates at least three new features with a reason for each, (2) selects features inside cross-validation, and (3) ends in a model that you can explain. Compare it with the same model on the original columns. Then write half a page: which of your features could stand in for age, sex or nationality, and would you keep them?

*There is no single correct answer. The solutions notebook gives a marking checklist.*

## Exam-style short answers

**E1.** Explain the steps of PCA and what an eigenvalue tells you. *(6 marks)*

**E2.** Compare filter, wrapper and embedded feature selection. Give one advantage and one weakness of each. *(6 marks)*

**E3.** "We selected the best features on the full dataset and then used 10-fold cross-validation, so our accuracy is reliable." Critically evaluate this statement. *(5 marks)*
