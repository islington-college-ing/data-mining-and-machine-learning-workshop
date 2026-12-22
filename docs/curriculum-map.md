# Curriculum map and document reconciliation

This page shows how the 12 taught weeks were built from the module documents, where those documents disagree, and which Learning Outcomes each topic serves.

**Sources compared**

| Short name | What it is | Used as the authority for |
|---|---|---|
| **Spec** | CC7184NI module specification (2024/25) | Learning Outcomes, indicative syllabus, level, assessment |
| **Plan A** | First 12-week plan in the teaching-plan document (a table) | Extra topics, readings, LO tags per week |
| **Plan B** | Second 12-week plan in the same document (a bulleted list) | Weekly order |
| **Brief** | The course team's build brief for this repository | Depth, practicals, extra techniques |

The teaching-plan document contains **two different plans**, one after the other. They cover similar ground in a different order, and each has topics the other lacks.

## 1. Where the two plans differ

| Week | Plan A (table) | Plan B (bulleted) | Taught here |
|---:|---|---|---|
| 1 | Introduction, applications, ethics, supervised vs unsupervised | Same, plus classification vs regression, overfitting, first look at metrics | Both combined |
| 2 | Data types and preprocessing, **start** of CRISP-DM | **All** of CRISP-DM, data quality | All of CRISP-DM and all preprocessing |
| 3 | CRISP-DM **in depth** | Linear and logistic regression | Regression |
| 4 | Logistic regression, cost functions, gradient descent | Neural networks (introduction) | Neural networks |
| 5 | Neural networks, backpropagation | Decision trees and ensembles | Trees and ensembles |
| 6 | CNNs, RNNs, dropout, regularization | Clustering (adds DBSCAN) | Clustering |
| 7 | Clustering (K-Means, hierarchical), distance metrics | Association rules | Association rules |
| 8 | Association rules | Model evaluation, bootstrapping, L1/L2, grid search | Evaluation |
| 9 | Evaluation basics, cross-validation, MSE, MAE | PCA, t-SNE, feature selection and engineering | Dimensionality reduction |
| 10 | Bias-variance, bagging, boosting, XGBoost | CNNs and RNNs | CNNs and RNNs |
| 11 | Transfer learning, AutoML, full CRISP-DM project | Same, plus generative AI, fairness, interpretability | Both combined |
| 12 | Recap, commercial risk, presentations, exam preparation | Recap, coursework support | Both combined |

## 2. How the differences were settled

1. **Plan B's order is used.** It gives CRISP-DM one full week and leaves room for trees (Week 5) and dimensionality reduction (Week 9), which Plan A has no week for. The Brief follows the same order.
2. **Nothing unique to Plan A is dropped.** Its extra items move to the matching week:

   | Only in Plan A | Now taught in |
   |---|---|
   | Cost functions and gradient descent | Week 3 |
   | Backpropagation in detail | Week 4 |
   | XGBoost, bagging and boosting by name | Week 5 |
   | Distance metrics | Week 6 |
   | MSE and MAE | Week 3 (first use), Week 8 (in depth) |
   | Dropout and learning-rate tuning | Week 10 |
   | Project mixing several techniques, such as clustering then classification | Week 11 |
   | Group presentations and peer feedback, exam technique | Week 12 |

3. **Nothing unique to Plan B is dropped** either: DBSCAN, bootstrapping, L1/L2, grid search, PCA, t-SNE, feature selection, generative AI, fairness and interpretability all keep their Plan B week.
4. **The Spec's syllabus is broader-brush.** It names logistic regression, neural networks, deep learning, cluster analysis, association analysis, CRISP and evaluation. It does not name trees, ensembles, linear regression, PCA or t-SNE. These stay in because both LO3 (choose suitable algorithms) and LO4 (compare techniques) need them.

## 3. Recommended adjustments to the weekly sequence

These are deliberate choices. Please change them if the teaching team prefers another arrangement.

| Adjustment | Why |
|---|---|
| Introduce accuracy, precision, recall, ROC-AUC and RMSE briefly in **Week 3**, then in depth in **Week 8** | Students need a way to judge the Week 3 to 7 models. Plan B also lists these metrics in Week 3. |
| Introduce bias-variance in **Week 5** and return to it in **Week 8** | Plan B places it with ensembles and Plan A places it with evaluation. Trees make it visible, and evaluation makes it measurable. |
| Treat ethics in **every** week's critical discussion, with full sessions in **Weeks 1 and 11** | Plan A has ethics in Week 1, Plan B in Week 11. |
| Keep SVM as a **supporting** method in Week 8 and the classification lab | It appears only in the Brief, "where relevant", and in neither module document. |
| Use a mix of small teaching datasets and applied datasets | The plans suggest Iris, Titanic, MNIST and CIFAR-10. The Brief asks for mostly real-world problems. |

**Reading list check.** Plan A pairs Week 5 (neural networks) with Géron chapters 9-10. In the 2nd edition, chapter 9 is *Unsupervised Learning Techniques*, and neural networks start at chapter 10. RNNs are in chapter 15, just outside the "11-14" given for deep learning. Plan A also points to chapter 2 of Yang for CRISP-DM, but that chapter is *Mathematical Foundations*. The corrected chapters are in [references.md](references.md).

## 4. Learning Outcomes

| Code | Learning Outcome (from the Spec) |
|---|---|
| **LO1** | Demonstrate a comprehensive understanding of data mining and machine learning fundamental concepts, algorithms and process |
| **LO2** | Demonstrate an understanding of the purpose and breadth of areas of application of data mining and machine learning |
| **LO3** | Identify machine learning algorithms appropriate for particular classes of problems |
| **LO4** | Undertake a comparative evaluation of the strengths and limitations of various data mining techniques |
| **LO5** | Comprehensive understanding of the state of the art techniques in data mining and machine learning |
| **LO6** | Demonstrate capacity to perform a self-directed piece of practical work that applies data mining techniques in a real-world problem and considers potential commercial risk |

### Coverage by week

| Week | Topic | LO1 | LO2 | LO3 | LO4 | LO5 | LO6 |
|---:|---|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | Introduction to data mining and ML | ● | ● | | | | |
| 2 | CRISP-DM and data preparation | ● | ● | | | | ○ |
| 3 | Regression and predictive modelling | ○ | | ● | ● | ● | ● |
| 4 | Neural network fundamentals | ○ | | ● | ● | ● | ● |
| 5 | Decision trees and ensembles | ○ | | ● | ● | ● | ● |
| 6 | Clustering | ○ | | ● | ● | | ● |
| 7 | Association rule mining | ○ | | ● | ● | | ● |
| 8 | Evaluation and optimization | ○ | | | ● | ● | ● |
| 9 | Dimensionality reduction and features | ○ | | ● | ● | ● | ○ |
| 10 | Advanced deep learning | ○ | | ● | ● | ● | ● |
| 11 | State of the art and case studies | ● | ● | ● | ● | ● | ● |
| 12 | Integration, capstone and coursework | ● | ● | ● | ● | ● | ● |

● main focus, as tagged in the Spec or Plan A. ○ supporting, judged by the authors of this repository. Trees, PCA and t-SNE have no LO tag in either document, so their tags are the authors' reading of the Spec's prediction and evaluation rows.

## 5. Topic inventory

Every topic, algorithm, technique and practical found in any source, and where it is taught. ✓ means the source names it.

| Topic | Spec | Plan A | Plan B | Brief | Week | LOs |
|---|:-:|:-:|:-:|:-:|---|---|
| Data mining: definition and purpose | ✓ | ✓ | ✓ | ✓ | 1 | LO1, LO2 |
| Machine learning: definition and purpose | ✓ | ✓ | ✓ | ✓ | 1 | LO1, LO2 |
| AI, ML, deep learning and data mining compared |  |  |  | ✓ | 1 | LO1 |
| Application areas (business, healthcare, finance, social media) | ✓ | ✓ | ✓ | ✓ | 1, 11 | LO2 |
| Supervised and unsupervised learning |  | ✓ | ✓ | ✓ | 1 | LO1, LO3 |
| Classification and regression | ✓ | ✓ | ✓ | ✓ | 1, 3 | LO1, LO3 |
| Data types, features, labels, observations |  | ✓ |  | ✓ | 1 | LO1 |
| Training, validation and test sets |  |  | ✓ | ✓ | 1, 8 | LO1, LO4 |
| Overfitting and underfitting |  | ✓ | ✓ | ✓ | 1, 5, 8 | LO1, LO4 |
| Ethical considerations |  | ✓ | ✓ | ✓ | 1, 11 | LO2, LO6 |
| Python, Jupyter, scikit-learn and TensorFlow setup | ✓ | ✓ | ✓ | ✓ | 1 | LO1 |
| Exploratory data analysis and visualization |  | ✓ | ✓ | ✓ | 1, 2 | LO1 |
| CRISP-DM, all six phases | ✓ | ✓ | ✓ | ✓ | 2, 11, 12 | LO1, LO6 |
| Missing values and imputation |  | ✓ | ✓ | ✓ | 2 | LO1 |
| Noisy data and outliers |  |  | ✓ | ✓ | 2 | LO1 |
| Normalization, standardization, feature scaling |  | ✓ | ✓ | ✓ | 2 | LO1 |
| Categorical (one-hot) encoding |  | ✓ | ✓ | ✓ | 2 | LO1 |
| Reusable preprocessing pipelines |  |  |  | ✓ | 2 | LO1, LO6 |
| Linear and multiple linear regression |  |  | ✓ | ✓ | 3 | LO3, LO4 |
| Polynomial regression |  |  |  | ✓ | 3 | LO3, LO4 |
| Logistic regression | ✓ | ✓ | ✓ | ✓ | 3 | LO3, LO4, LO5 |
| Binary and multiclass classification |  | ✓ |  | ✓ | 3 | LO3 |
| Cost / loss functions |  | ✓ |  | ✓ | 3, 4 | LO1, LO3 |
| Gradient descent |  | ✓ |  | ✓ | 3, 4 | LO1, LO3 |
| Baseline comparison |  |  | ✓ | ✓ | 3, 8 | LO4 |
| Credit scoring and churn use cases |  |  | ✓ | ✓ | 3, 5 | LO2, LO6 |
| Perceptron and artificial neuron |  | ✓ | ✓ | ✓ | 4 | LO3, LO5 |
| Multilayer perceptron, hidden layers |  | ✓ | ✓ | ✓ | 4 | LO3, LO5 |
| Activation functions |  | ✓ | ✓ | ✓ | 4 | LO3, LO5 |
| Backpropagation |  | ✓ |  | ✓ | 4 | LO1, LO5 |
| Optimizers |  |  |  | ✓ | 4, 10 | LO5 |
| MNIST digit classification |  | ✓ | ✓ | ✓ | 4, 10 | LO3, LO4 |
| Neural network against logistic regression |  |  | ✓ | ✓ | 4 | LO4 |
| Decision trees, entropy, information gain, Gini |  |  | ✓ | ✓ | 5 | LO3, LO4 |
| Random forest |  | ✓ | ✓ | ✓ | 5 | LO3, LO4 |
| Bagging and boosting |  | ✓ |  | ✓ | 5 | LO4, LO5 |
| Gradient boosting |  |  | ✓ | ✓ | 5 | LO4, LO5 |
| XGBoost |  | ✓ |  | ✓ | 5 | LO4, LO5 |
| Feature importance |  |  | ✓ | ✓ | 5, 11 | LO4, LO5 |
| Bias-variance trade-off |  | ✓ | ✓ | ✓ | 5, 8 | LO4 |
| K-Means | ✓ | ✓ | ✓ | ✓ | 6 | LO3, LO4 |
| Hierarchical / agglomerative clustering |  | ✓ | ✓ | ✓ | 6 | LO3, LO4 |
| DBSCAN |  |  | ✓ | ✓ | 6 | LO3, LO4 |
| Distance metrics (Euclidean, Manhattan) |  | ✓ |  | ✓ | 6 | LO1, LO4 |
| Silhouette score and elbow method |  | ✓ | ✓ | ✓ | 6 | LO4 |
| Customer segmentation |  | ✓ | ✓ | ✓ | 6 | LO3, LO6 |
| Anomaly detection |  |  | ✓ | ✓ | 6, 11 | LO2, LO3 |
| Market basket analysis | ✓ | ✓ | ✓ | ✓ | 7 | LO3, LO6 |
| Apriori |  | ✓ | ✓ | ✓ | 7 | LO3, LO4 |
| FP-Growth |  | ✓ | ✓ | ✓ | 7 | LO3, LO4 |
| Support, confidence, lift |  | ✓ | ✓ | ✓ | 7 | LO4 |
| Holdout, K-fold and stratified K-fold |  | ✓ | ✓ | ✓ | 8 | LO4 |
| Bootstrapping |  |  | ✓ | ✓ | 8 | LO4 |
| Confusion matrix, accuracy, precision, recall, F1 |  | ✓ | ✓ | ✓ | 3, 8 | LO4 |
| ROC, AUC, precision-recall curve |  | ✓ | ✓ | ✓ | 3, 8 | LO4 |
| MAE, MSE, RMSE, R-squared |  | ✓ | ✓ | ✓ | 3, 8 | LO4 |
| L1 and L2 regularization |  | ✓ | ✓ | ✓ | 8, 10 | LO4, LO5 |
| Grid search and randomized search |  |  | ✓ | ✓ | 8 | LO4, LO5 |
| Support vector machine (supporting topic) |  |  |  | ✓ | 8 | LO3, LO4 |
| PCA |  |  | ✓ | ✓ | 9 | LO3, LO4, LO5 |
| t-SNE |  |  | ✓ | ✓ | 9 | LO4, LO5 |
| Feature selection and correlation analysis |  |  | ✓ | ✓ | 9 | LO4 |
| Feature engineering, structured and unstructured data |  |  | ✓ | ✓ | 2, 9 | LO4, LO6 |
| High-dimensional data (image features / gene expression) |  |  | ✓ | ✓ | 9 | LO4 |
| CNN: convolution, filters, pooling |  | ✓ | ✓ | ✓ | 10 | LO3, LO5 |
| RNN and sequence modelling |  | ✓ | ✓ | ✓ | 10 | LO3, LO5 |
| Dropout and overfitting prevention |  | ✓ |  | ✓ | 10 | LO4, LO5 |
| Learning-rate tuning and training curves |  | ✓ |  | ✓ | 3, 4, 10 | LO4, LO5 |
| CIFAR-10 image classification |  | ✓ | ✓ | ✓ | 10 | LO3, LO5 |
| CNN against classical ML |  |  | ✓ | ✓ | 10 | LO4 |
| Sentiment analysis |  |  | ✓ | ✓ | 10, 11 | LO2, LO5 |
| Transfer learning |  | ✓ | ✓ | ✓ | 11 | LO5 |
| AutoML |  | ✓ | ✓ | ✓ | 11 | LO5 |
| Generative AI in ML pipelines |  |  | ✓ | ✓ | 11 | LO5 |
| Explainable AI, SHAP and LIME |  |  | ✓ | ✓ | 11 | LO4, LO5 |
| Fairness, bias, privacy, responsible AI |  |  | ✓ | ✓ | 11 | LO2, LO6 |
| Commercial risk | ✓ | ✓ | ✓ | ✓ | 11, 12 | LO6 |
| Deployment considerations |  | ✓ | ✓ | ✓ | 2, 11 | LO6 |
| Predictive maintenance |  |  | ✓ | ✓ | 11 | LO3, LO6 |
| Fraud detection |  |  | ✓ | ✓ | 11 | LO3, LO6 |
| Recommendation systems |  |  | ✓ | ✓ | 11 | LO3, LO6 |
| Integrated project (several techniques together) |  | ✓ |  | ✓ | 11, 12 | LO6 |
| Capstone, presentations and peer feedback |  | ✓ |  | ✓ | 12 | LO6 |
| Coursework guidance (2,000 words and application) | ✓ | ✓ | ✓ | ✓ | 12 | LO1, LO2, LO3, LO4, LO5, LO6 |
| Examination preparation | ✓ | ✓ | ✓ | ✓ | 12 | LO1, LO2, LO3, LO4, LO5 |

**85 topics, none dropped.** Topics marked only under Brief go beyond the module documents and support them.
