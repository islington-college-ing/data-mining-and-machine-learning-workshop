# Glossary

[Course home](../README.md) · [Formula reference](formula-reference.md)

Short meanings in plain English. The number shows the week that explains the term.

**Jump to:** [A](#a-to-c) · [D](#d-to-f) · [G](#g-to-k) · [L](#l-to-o) · [P](#p-to-r) · [S](#s-to-z)

## A to C

| Term | Meaning | Week |
|---|---|:-:|
| Accuracy | Share of predictions that are right | 1, 8 |
| Activation function | The bend a neuron applies to its total, such as ReLU | 4 |
| Agglomerative clustering | Joining the two closest groups again and again | 6 |
| Apriori | Finds frequent itemsets level by level, skipping sets that cannot be frequent | 7 |
| AUC | Area under the ROC curve: the chance that a random positive case is ranked above a random negative one | 8 |
| AutoML | Software that searches for a good model and settings for you | 11 |
| Backpropagation | Working out how much each weight caused the error, from the last layer back to the first | 4 |
| Bagging | Training models on random samples with replacement and averaging them | 5 |
| Baseline | The score of a very simple method, used for comparison | 1 |
| Batch | The rows used for one update of the weights | 4 |
| Bias (error) | Being wrong in the same direction every time, because the model is too simple | 5, 8 |
| Bias (social) | Treating some groups unfairly | 11 |
| Boosting | Training models one after another, each correcting the last | 5 |
| Bootstrap | Sampling rows with replacement | 5, 8 |
| Centroid | The mean point of a cluster | 6 |
| Class imbalance | One class is much rarer than the other | 8 |
| Classification | Predicting a category | 1 |
| CNN | Convolutional neural network: slides small filters over an image | 10 |
| Confidence (rule) | How often the second item appears when the first does | 7 |
| Confusion matrix | Table of right and wrong predictions for each class | 3, 8 |
| Cost function | The average loss over the data, which training makes small | 3 |
| CRISP-DM | Six-phase process for data mining projects | 2 |
| Cross-validation | Repeating the train and test split so that every row is tested once | 8 |

## D to F

| Term | Meaning | Week |
|---|---|:-:|
| Data leakage | Information from the test data or the future slips into training | 2 |
| DBSCAN | Finds dense areas as clusters and marks lonely points as noise | 6 |
| Decision boundary | The line or surface where the predicted class changes | 3 |
| Deep learning | Machine learning with many-layered neural networks | 1, 4 |
| Dimensionality reduction | Describing the data with fewer columns | 9 |
| Drift | The world changes and the model slowly becomes wrong | 11 |
| Dropout | Switching off random neurons in training to reduce overfitting | 10 |
| EDA | Exploratory data analysis: looking at data before modelling | 1 |
| Elbow method | Choosing the number of clusters where the improvement slows down | 6 |
| Ensemble | Several models combined into one prediction | 5 |
| Entropy | Measure of how mixed a set of labels is | 5 |
| Epoch | One pass through all training rows | 4 |
| Explainable AI | Methods that show why a model gave an answer | 11 |
| F1-score | One number that combines precision and recall | 8 |
| Feature | An input column | 1 |
| Feature engineering | Making new, more useful columns | 2, 9 |
| FP-Growth | Finds frequent itemsets by packing receipts into a tree | 7 |

## G to K

| Term | Meaning | Week |
|---|---|:-:|
| Generalization | Working well on new data | 1 |
| Generative AI | Models that create text, images or code | 11 |
| Gini impurity | Chance that two random picks from a node differ | 5 |
| Gradient | The slope of the cost for each weight | 3 |
| Gradient descent | Taking small steps downhill on the cost | 3 |
| Grid search | Trying every combination of listed settings | 8 |
| Hyperparameter | A setting that you choose before training | 1, 8 |
| Imputation | Filling in missing values | 2 |
| Inertia | Total squared distance from points to their centroids | 6 |
| Information gain | How much a split reduces entropy | 5 |
| Itemset | A set of items on one receipt | 7 |
| K-fold | Cross-validation with K parts | 8 |
| K-Means | Finds K clusters by moving centroids | 6 |
| Kernel | In a CNN, a small filter. In an SVM, a similarity function. | 8, 10 |

## L to O

| Term | Meaning | Week |
|---|---|:-:|
| L1, lasso | Penalty that sets some weights to zero | 8 |
| L2, ridge | Penalty that makes all weights smaller | 8 |
| Learning rate | Size of each step in training | 3 |
| Lift | How much more often two items sell together than by chance. 1 means no link. | 7 |
| LIME | Explains one prediction with a small local model | 11 |
| Linkage | The rule for measuring distance between groups | 6 |
| Log loss | Penalty for wrong probabilities. Confident mistakes cost most. | 3 |
| Loss | How bad one prediction is | 1 |
| LSTM | A recurrent network with a memory that lasts longer | 10 |
| Model card | Short document on a model's purpose, tests and limits | 11 |
| Multicollinearity | Features that repeat the same information | 3 |
| Neuron | Multiplies inputs by weights, adds a bias, applies an activation | 4 |
| Normalization | Rescaling to a fixed range such as 0 to 1 | 2 |
| One-hot encoding | One yes/no column for each category | 2 |
| Optimizer | The rule for updating weights, such as SGD or Adam | 4 |
| Outlier | A value far from the others | 2 |
| Out-of-bag error | Error on the rows that a bagged tree did not see | 5 |
| Overfitting | Memorizing the training data, noise included | 1 |

## P to R

| Term | Meaning | Week |
|---|---|:-:|
| Parameter | A number that the model learns | 1 |
| PCA | Principal component analysis: new axes in the directions of most variance | 9 |
| Perceptron | The earliest single-neuron classifier | 4 |
| Perplexity | t-SNE setting: roughly how many neighbours matter | 9 |
| Pipeline | Preparation steps and model joined into one object | 2 |
| Pooling | Shrinking an image by keeping the largest or average value in each area | 10 |
| Precision | Of the cases flagged, the share that were right | 3, 8 |
| Pruning | Cutting back a decision tree | 5 |
| Random forest | Bagged trees that also see random columns | 5 |
| Recall | Of the real cases, the share that were found | 3, 8 |
| Regression | Predicting a number | 1 |
| Regularization | Discouraging complex models | 8 |
| ReLU | Activation that turns negatives into zero | 4 |
| Residual | True value minus predicted value | 3 |
| RMSE | Typical size of the error, in the units of the target | 3, 8 |
| RNN | Recurrent neural network: reads a sequence step by step | 10 |
| ROC curve | Recall against false alarms at every threshold | 8 |
| R-squared | Share of the variation that the model explains | 3 |

## S to Z

| Term | Meaning | Week |
|---|---|:-:|
| SHAP | Shares one prediction fairly between the features | 11 |
| Sigmoid | S-shaped curve that turns a score into a probability | 3 |
| Silhouette score | How well points fit their own cluster, from -1 to 1 | 6 |
| Softmax | Turns several scores into probabilities that add up to 1 | 3 |
| Specificity | Of the negative cases, the share correctly left alone | 8 |
| Stacking | A model that learns how to combine other models | 11 |
| Standardization | Rescaling to mean 0 and standard deviation 1 | 2 |
| Stratified split | Keeping the class shares equal in every part | 8 |
| Supervised learning | Learning from examples with known answers | 1 |
| Support | Share of receipts that contain an itemset | 7 |
| SVM | Support vector machine: finds the widest gap between classes | 8 |
| Synthetic data | Data invented by a program | 1 |
| Target | The column to predict | 1 |
| TF-IDF | Weights words by how often they appear here and how rare they are elsewhere | 9 |
| Threshold | The probability above which we say yes | 3, 8 |
| Transfer learning | Reusing a model trained on another task | 11 |
| t-SNE | Draws high-dimensional neighbours close together on a flat map | 9 |
| Underfitting | Too simple to capture the pattern | 1 |
| Unsupervised learning | Finding structure without answers | 1 |
| Variance (error) | Changing a lot when the training data changes | 5, 8 |
| Weight | How strongly an input counts | 3 |
