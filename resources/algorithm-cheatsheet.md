# Algorithm cheat sheet

[Course home](../README.md) · [Formula reference](formula-reference.md) · [Glossary](glossary.md)

## Where to start

```mermaid
flowchart TD
    A["What do you want?"] --> B["Predict a known target"]
    A --> C["Find structure, no target"]
    B --> D["A number"] --> D1["Linear regression first,<br/>then boosted trees"]
    B --> E["A category"] --> E1["Logistic regression first,<br/>then forest or boosting"]
    B --> F["From images, sound or text"] --> F1["Transfer learning, CNN,<br/>or TF-IDF with a linear model"]
    C --> G["Groups of rows"] --> G1["K-Means, then DBSCAN<br/>if shapes are odd"]
    C --> H["Items that go together"] --> H1["Apriori or FP-Growth"]
    C --> I["Fewer columns"] --> I1["PCA, or t-SNE for a picture"]
    C --> J["Unusual rows"] --> J1["Isolation forest or DBSCAN"]
```

**Rule of thumb:** build the simplest suitable model first. Keep a more complex one only if it wins by more than the noise between folds.

## Supervised methods

| Method | Good at | Watch out for | Scale features? | Easy to explain? | First settings to tune | Week |
|---|---|---|:-:|:-:|---|:-:|
| Linear regression | Quick, clear baseline for numbers | Curves, outliers, features that repeat each other | For ridge and lasso | Yes | Penalty strength | 3 |
| Logistic regression | Clear baseline for classes, usable probabilities | Curved boundaries | Yes | Yes | Penalty strength | 3 |
| K-nearest neighbours | Small data, odd shapes | Many features, large data, slow predictions | **Yes** | Partly | `k` | 1 |
| Decision tree | Rules people can read | Overfitting, unstable | No | Yes | `max_depth`, `min_samples_leaf` | 5 |
| Random forest | Strong with little tuning | Size, slower predictions, biased impurity importance | No | Partly | Number of trees, `max_features` | 5 |
| Gradient boosting, XGBoost | Often among the best on tables | Overfits without care, more settings | No | Partly | `learning_rate` with number of trees, depth | 5 |
| SVM with RBF kernel | Medium data, curved boundaries | Slow on many rows, no direct probabilities | **Yes** | No | `C`, `gamma` | 8 |
| Multilayer perceptron | Flexible, large data | Needs tuning, rarely wins on small tables | **Yes** | No | Learning rate, size, dropout | 4 |
| CNN | Images | Data, computing time | Pixels to 0-1 | No | Learning rate, filters, dropout | 10 |
| RNN, LSTM | Sequences | Slow; simple baselines are hard to beat | Yes | No | Units, sequence length | 10 |

## Unsupervised methods

| Method | Good at | Watch out for | Scale features? | You must choose | Week |
|---|---|---|:-:|---|:-:|
| K-Means | Round groups, large data | Outliers, long shapes, uneven sizes | **Yes** | `k` | 6 |
| Agglomerative | Small data, seeing the hierarchy | Memory grows with rows squared | **Yes** | Linkage, where to cut | 6 |
| DBSCAN | Odd shapes, finds noise | Groups of different density | **Yes** | `eps`, `min_samples` | 6 |
| Apriori, FP-Growth | Items bought together | Too many rules, coincidences | No | Support, confidence, lift | 7 |
| PCA | Compressing linked columns | Only straight-line structure, harder to interpret | Usually | Number of components | 9 |
| t-SNE | Pictures of neighbourhoods | Sizes and distances between groups mean little | Usually | Perplexity | 9 |
| Isolation forest | Rare, unusual rows | "Unusual" is not the same as "bad" | No | Expected share of anomalies | 11 |

## Which measure?

| Situation | Use | Avoid |
|---|---|---|
| Balanced classes, equal costs | Accuracy, F1 | |
| Rare class | Precision-recall curve, average precision, recall at a fixed number of alerts | Accuracy |
| A missed case is very expensive | Recall, total cost | Accuracy |
| A false alarm is very expensive | Precision, total cost | Recall alone |
| Ranking cases for people to check | ROC-AUC, precision in the top cases | A fixed 0.5 threshold |
| Numbers, with some big errors that matter most | RMSE | MAE alone |
| Numbers, with outliers you accept | MAE | RMSE alone |
| Clusters with no labels | Silhouette, stability, usefulness to the business | Any single number alone |

## Overfitting or underfitting?

| Training score | Validation score | Diagnosis | Try |
|---|---|---|---|
| High | Much lower | **Overfitting** | More data, simpler model, regularization, dropout, early stopping |
| Low | Low and close | **Underfitting** | Better features, more flexible model, train longer |
| High | High and close | Good | Stop, and test once |
| Low | Higher | Suspicious | Check the split and look for leakage or a tiny validation set |

## Ten checks before you trust a result

1. Is there a baseline?
2. Was the split made before scaling, imputing and selecting?
3. Could any feature contain the answer?
4. Are copies of the same person or item in both parts?
5. If time matters, was the past used to predict the future?
6. Was the test set used once?
7. How large is the spread between folds?
8. Does the measure fit the cost of mistakes?
9. Who does the model fail most often?
10. Would someone else get the same number from your code?
