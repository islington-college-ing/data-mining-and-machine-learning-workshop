# Week 11: State of the art and real-world applications

[Course home](../README.md) · Previous: [Week 10](../week-10/README.md) · Next: [Week 12](../week-12/README.md)

**In one line:** the newest methods, how to explain and check a model, and how to decide whether anyone should use it.

**Learning Outcomes:** LO1, LO2, LO3, LO4, LO5, LO6

## Do it in this order

| Step | What | Time |
|---:|---|---:|
| 1 | Read the [lecture notes](lecture-notes.md) | 100 min |
| 2 | Follow the [workshop guide](workshop-guide.md) with the notebooks below | 2 h |
| 3 | Read two [case studies](../capstone-projects/nepal-case-studies/README.md) that are close to your coursework idea | 40 min |
| 4 | Try the [exercises](exercises/exercises.md) | 2 h |
| 5 | Check the [solutions](solutions/solutions.ipynb) | 30 min |

## Notebooks

**In class:** the lecturer uses the [Week 11 lab slides](../slides/week-11-lab-state-of-the-art-and-real-world-applications.pptx), with each step to follow.

| Notebook | What you do | Open in Colab |
|---|---|---|
| [1. Explainability and fairness](notebooks/01_explainability_and_fairness.ipynb) | Calculate SHAP values by hand, write LIME from scratch, and audit a credit model | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-11/notebooks/01_explainability_and_fairness.ipynb) |
| [2. Fraud and predictive maintenance](notebooks/02_fraud_and_predictive_maintenance.ipynb) | Turn costs into a threshold, stack models, and compare them with Isolation Forest | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-11/notebooks/02_fraud_and_predictive_maintenance.ipynb) |
| [3. Recommendation and sentiment](notebooks/03_recommendation_and_sentiment.ipynb) | Build three recommenders from scratch, meet the cold start, and read the weights of words | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-11/notebooks/03_recommendation_and_sentiment.ipynb) |
| [4. Transfer learning and AutoML](notebooks/04_transfer_learning_and_automl.ipynb) | Reuse a network with few labels, write a small AutoML, catch a leak, and watch a model go stale | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-11/notebooks/04_transfer_learning_and_automl.ipynb) |

## Case studies

- [Nepal case studies](../capstone-projects/nepal-case-studies/README.md): loans, students, healthcare, maize, hotels, wallets, retail and electricity
- [Global case studies](../capstone-projects/global-case-studies/README.md): churn, card fraud, maintenance, images, spam, sentiment, recommendation and network security

## Topics covered

Transfer learning · fine-tuning · AutoML · successive halving · generative AI in ML workflows · voting and stacking · feature importance · permutation importance · partial dependence · SHAP · LIME · interpretability and explanation · responsible AI · fairness measures and their conflicts · bias · privacy · commercial risk · deployment · monitoring · drift · model cards · fraud detection · predictive maintenance · recommendation systems · healthcare prediction · financial risk · sentiment analysis

## Datasets

`german_credit`, `movie_sentences` and Fashion-MNIST (real). `telco_churn` (fictional sample). `wallet_transactions`, `hydropower_sensors`, `product_ratings` and `hotel_bookings` (synthetic). See the [dataset catalogue](../docs/dataset-catalog.md). Fashion-MNIST is a download of about 30 MB.

## Interactive lab

Open the [classification lab](../interactive-labs/README.md) and move the threshold. Decide on two costs first, and look for the threshold that they imply.
