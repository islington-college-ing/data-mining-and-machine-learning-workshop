# Global case studies

Eight well-known applications of data mining and machine learning. Where a dataset must be downloaded by hand, the page says so, gives the steps, and reports **no** results for it. A runnable stand-in then shows the same method.

| Case | Task | Data | Did we run it? | Main notebook | Learning Outcomes |
|---|---|---|---|---|---|
| [1. Customer churn](01-customer-churn.md) | Classification with profit | Fictional sample by IBM, `telco_churn` | Yes | [Week 5, boosting](../../week-05/notebooks/03_boosting_and_xgboost.ipynb) | LO2, LO3, LO4, LO6 |
| [2. Credit card fraud](02-credit-card-fraud.md) | Rare-event classification | Real, **needs download** (Kaggle account) | No. Stand-in: [wallet fraud](../nepal-case-studies/06-wallet-fraud.md) | [Week 11, fraud detection](../../week-11/notebooks/02_fraud_and_predictive_maintenance.ipynb) | LO2, LO3, LO4, LO6 |
| [3. Predictive maintenance](03-predictive-maintenance.md) | Rare-event classification | AI4I 2020, synthetic, **needs download** (UCI) | Stand-in only: synthetic `hydropower_sensors` | [Week 11, predictive maintenance](../../week-11/notebooks/02_fraud_and_predictive_maintenance.ipynb) | LO2, LO3, LO4, LO6 |
| [4. Image classification](04-image-classification.md) | Multiclass images | Real, Fashion-MNIST | Yes | [Week 10, CNN](../../week-10/notebooks/02_cnn_image_classification.ipynb) | LO2, LO3, LO4, LO5 |
| [5. Spam detection](05-spam-detection.md) | Text classification | Real SMS data, **needs download** (UCI) | Stand-in only: real film sentences | [Week 11, sentiment](../../week-11/notebooks/03_recommendation_and_sentiment.ipynb) | LO2, LO3, LO4, LO6 |
| [6. Sentiment analysis](06-sentiment-analysis.md) | Text classification | Real, `movie_sentences` | Yes | [Week 11, sentiment](../../week-11/notebooks/03_recommendation_and_sentiment.ipynb) | LO2, LO3, LO4, LO5 |
| [7. Product recommendation](07-product-recommendation.md) | Ranking | Synthetic, `product_ratings` | Yes | [Week 11, recommendation](../../week-11/notebooks/03_recommendation_and_sentiment.ipynb) | LO2, LO3, LO4, LO5, LO6 |
| [8. Network intrusion](08-network-intrusion.md) | Anomaly detection | UNSW-NB15, **needs download** (free for academic research) | Stand-in only: small synthetic demonstration | [Week 11, fraud detection](../../week-11/notebooks/02_fraud_and_predictive_maintenance.ipynb) | LO2, LO3, LO4, LO6 |

## Compare the cases

Four of these cases look different and share one shape. Fraud, machine failure, spam and intrusion are all **rare and costly events**. In each one:

- accuracy is misleading, and the precision-recall curve is better
- the threshold comes from costs and from how many alerts people can check
- unlabelled methods help to find what nobody has labelled yet
- the thing that you want to catch may change because you are catching it

**Try this:** choose two of the four and list three ways in which they differ. Start with who suffers from a false alarm.

More cases: [Nepal case studies](../nepal-case-studies/README.md) · [Week 11](../../week-11/README.md) · [Project guidelines](../project-guidelines.md)
