# Data Mining and Machine Learning Workshop

**CC7184NI · MSc in Information Technology · Level 7 · Islington College**

Prepared by **Er. Prabin Silwal**

![Python 3.10 to 3.13](https://img.shields.io/badge/Python-3.10%20to%203.13-3776AB) ![scikit-learn 1.5 or newer](https://img.shields.io/badge/scikit--learn-1.5%20or%20newer-F7931E) ![TensorFlow with Keras](https://img.shields.io/badge/TensorFlow-Keras-FF6F00)

A 12-week practical course that you can read, run and play with: lecture notes, Python notebooks, interactive labs, class slides, real problems from Nepal and the world, and help with your assessments.

**New here?** [Start in five minutes](#start-in-five-minutes) · **In class?** [Find your week](#twelve-week-navigation) · **Want to experiment?** [Open the labs](#interactive-labs) · **Assessment coming?** [Prepare here](#assessment-preparation)

## Module overview

Data mining finds useful patterns in data. Machine learning builds models that learn from data. This module teaches you to do both, to explain the mathematics, and to judge whether the result should be used at all.

Every topic follows the same path:

```mermaid
flowchart LR
    A["Theory"] --> B["Mathematics"] --> C["Algorithm"] --> D["Python"] --> E["Visualization"] --> F["Experiment"] --> G["Evaluation"] --> H["Real problem"] --> I["Critical analysis"]
```

You need no earlier experience with machine learning. Basic Python helps. More detail is in the [course overview](docs/course-overview.md).

## Learning Outcomes

| Code | By the end of the module you can |
|---|---|
| **LO1** | Explain the fundamental concepts, algorithms and process of data mining and machine learning |
| **LO2** | Describe where they are used, and for what purpose |
| **LO3** | Choose suitable algorithms for a class of problems |
| **LO4** | Compare the strengths and limits of different techniques |
| **LO5** | Understand the state of the art |
| **LO6** | Carry out your own practical project and consider its commercial risk |

This is a short version. The [official wording](docs/learning-outcomes.md) and the [map of all topics](docs/curriculum-map.md) are in the docs.

## Start in five minutes

1. Open [Week 1](week-01/README.md).
2. In the table **Notebooks**, click **Launch**. The notebook opens in Google Colab, in your browser.
3. Sign in with a Google account. If Colab warns that the notebook is not from Google, choose **Run anyway**.
4. Click the first cell and press `Shift+Enter`. Wait for `Workshop code found.`
5. Run the other cells one by one, and read the text between them.

You have not installed anything, and you cannot break anything.

## How to use this repository

| You want to | Go to |
|---|---|
| Learn a topic | The `lecture-notes.md` of that week |
| Follow the workshop | The `workshop-guide.md` of that week |
| Run the code | The `notebooks` folder, or a **Launch** link |
| Practise, then check yourself | `exercises`, then `solutions` |
| See how a setting changes a model | The [interactive labs](interactive-labs/README.md) |
| Look up a formula, a method or a word | [Formulas](resources/formula-reference.md) · [Algorithms](resources/algorithm-cheatsheet.md) · [Glossary](resources/glossary.md) |
| Teach a class | The [lab slides](slides/README.md) and the workshop guides |

**New to GitHub?** Click a folder or a file name to open it. Click the repository name at the top of the page to come back here. To download everything, press the green **Code** button and choose **Download ZIP**.

## Environment setup

Choose one route. The [setup guide](docs/setup-guide.md) explains each step and solves common problems.

| Route | Best for |
|---|---|
| **Google Colab** | Starting now, or an older computer |
| **Jupyter on your computer** | Working offline, and running the interactive labs |
| **VS Code** | Students who already use it |

On your own computer, the short version is:

```bash
git clone https://github.com/islington-college-ing/data-mining-and-machine-learning-workshop
cd data-mining-and-machine-learning-workshop
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

No exercise needs a graphics card.

## Twelve-week navigation

| Week | Topic | Main Algorithms | Practical Lab | Learning Outcomes |
|:-:|---|---|---|---|
| [1](week-01/README.md) | Introduction to data mining and machine learning | Logistic regression, K-nearest neighbours, K-Means, a first neural network | Electricity in Nepal, and which students may leave | LO1, LO2 |
| [2](week-02/README.md) | CRISP-DM and data preparation | Imputation, scaling, encoding, pipelines | Take a loan problem through all six phases | LO1, LO2, LO6 |
| [3](week-03/README.md) | Regression and predictive modelling | Linear, multiple, polynomial and logistic regression, gradient descent | Property prices in Kathmandu and California, credit risk | LO1, LO3, LO4, LO5, LO6 |
| [4](week-04/README.md) | Neural network fundamentals | Perceptron, multilayer perceptron, backpropagation | Handwritten digits and customer churn | LO3 to LO6 |
| [5](week-05/README.md) | Decision trees and ensembles | Decision tree, bagging, random forest, AdaBoost, gradient boosting, XGBoost | A fair competition on customer churn | LO3 to LO6 |
| [6](week-06/README.md) | Clustering | K-Means, hierarchical, DBSCAN | Segment retail customers | LO3, LO4, LO6 |
| [7](week-07/README.md) | Association rule mining | Apriori, FP-Growth | Supermarket receipts | LO3, LO4, LO6 |
| [8](week-08/README.md) | Evaluation and optimization | Cross-validation, bootstrap, L1 and L2, grid and random search, SVM | Put a price on wrong alarms | LO3 to LO6 |
| [9](week-09/README.md) | Dimensionality reduction and feature engineering | PCA, t-SNE, feature selection | Images and genes with hundreds of columns | LO3 to LO6 |
| [10](week-10/README.md) | Advanced deep learning | CNN, RNN, LSTM, dropout | Clothing pictures, electricity demand, film reviews | LO3 to LO6 |
| [11](week-11/README.md) | State of the art and real applications | Transfer learning, AutoML, stacking, SHAP, LIME, Isolation Forest, recommenders | Fairness hearing, fraud, maintenance, recommendation | LO1 to LO6 |
| [12](week-12/README.md) | Integration, capstone and coursework | Everything above, combined | From a question to a working application | LO1 to LO6 |

Each week has a home page, notes, a two-hour workshop guide, notebooks, exercises in four levels, and solutions.

## Interactive labs

Seven playgrounds where you move a slider and the model changes: regression, classification, neural networks, clustering, association rules, model evaluation and dimensionality reduction.

```bash
streamlit run interactive-labs/app.py
```

No Python on your computer? Open [`labs_in_colab.ipynb`](interactive-labs/labs_in_colab.ipynb) in Colab. The [labs page](interactive-labs/README.md) lists every control, and each lab has [class slides](slides/README.md) with the steps.

## Google Colab

Every weekly notebook has a **Launch** link on its week page and a Colab button at the top. The first cell fetches the shared code and the data. Colab forgets your changes, so choose **File > Save a copy in Drive** to keep them.

## Datasets

The [dataset catalogue](docs/dataset-catalog.md) lists each dataset with its source, licence and limits. Load one by name:

```python
from dmml.datasets import describe, load

describe("german_credit")
data = load("german_credit")
```

> **Synthetic data is labelled synthetic.** We created several datasets about Nepal for teaching, because suitable public data was not available. Never quote them as facts about Nepal.

## Assessment preparation

| Assessment | Weight | Prepare with |
|---|---:|---|
| Coursework: a 2,000-word report and an application, Week 13 | 50% | [Assessment guide](docs/assessment-guide.md) · [Project guidelines](capstone-projects/project-guidelines.md) · [Capstone template](week-12/notebooks/01_capstone_template.ipynb) |
| Unseen examination, two hours, Week 15 | 50% | [Practice questions and paper](resources/practice-questions.md) · [Formula reference](resources/formula-reference.md) |

Look for ideas in the case studies for [Nepal](capstone-projects/nepal-case-studies/README.md) and the [world](capstone-projects/global-case-studies/README.md). Your own brief from the college always comes first, and your work must be your own.

## Recommended learning sequence

**Each week:** read the notes before class → do the workshop → finish the notebooks and change the settings → play in the lab → try the exercises → check the solutions → answer the self-assessment questions without notes.

**In order:** Weeks 1 to 3 are the base for everything. After that, Weeks 4 and 5, and Weeks 6 and 7, can change places. Do Week 8 before you start your coursework models, and do Week 4 before Week 10.

**Short of time?** Read the summary (section 20) of each week's notes, do notebook 1, and answer the beginner exercises.

## Contributing

Found a mistake or have an idea? Read [how to contribute](CONTRIBUTING.md). Students are welcome.

The [implementation tracker](docs/implementation-tracker.md) shows what has been tested, what has not, and the known issues.

## Academic references

The core textbooks are Géron (2019), *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, and Zaki and Meira (2020), *Data Mining and Machine Learning: Fundamental Concepts and Algorithms*. All books and papers are in the [references](docs/references.md), and the best next steps are in [further reading](resources/further-reading.md).
