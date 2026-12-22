# Nepal case studies

Eight worked cases in a Nepal setting. Each one goes from the problem to a possible deployment, with a short program that we ran and the output that it gave.

**Read this first.** Most of this data is **synthetic**: a program invented it, so that you can practise freely. Never quote those results as facts about Nepal. Two cases use real data. The healthcare case uses real patients from the **United States**, not from Nepal. The electricity case uses real yearly figures **for Nepal**.

| Case | Task | Data | Main notebook | Learning Outcomes |
|---|---|---|---|---|
| [1. Loan default](01-loan-default.md) | Classification with costs | Synthetic, `nepal_loans` | [Week 3, logistic regression](../../week-03/notebooks/03_logistic_regression.ipynb) | LO2, LO3, LO4, LO6 |
| [2. Student drop-out](02-student-dropout.md) | Ranking with a limited number of calls | Synthetic, `nepal_students` | [Week 1, first models](../../week-01/notebooks/02_first_models.ipynb) | LO2, LO3, LO4, LO6 |
| [3. Healthcare risk](03-healthcare-risk.md) | Classification, recall first | **Real, not Nepali** (scikit-learn breast cancer) | [Week 8, metrics and thresholds](../../week-08/notebooks/01_metrics_and_thresholds.ipynb) | LO2, LO3, LO4, LO6 |
| [4. Maize yield](04-maize-yield.md) | Regression | Synthetic, `maize_yield` | [Week 3, polynomial regression](../../week-03/notebooks/02_polynomial_and_gradient_descent.ipynb) | LO2, LO3, LO4, LO6 |
| [5. Hotel cancellations](05-hotel-cancellations.md) | Probability forecasting | Synthetic, `hotel_bookings` | [Week 2, CRISP-DM walkthrough](../../week-02/notebooks/01_crisp_dm_walkthrough.ipynb) | LO2, LO3, LO4, LO6 |
| [6. Wallet fraud](06-wallet-fraud.md) | Rare-event classification | Synthetic, `wallet_transactions` | [Week 11, fraud detection](../../week-11/notebooks/02_fraud_and_predictive_maintenance.ipynb) | LO2, LO3, LO4, LO6 |
| [7. Retail segments and baskets](07-retail-segmentation-and-baskets.md) | Clustering and association rules | Synthetic, `nepal_retail_customers` and `nepal_baskets` | [Week 6, customer segmentation](../../week-06/notebooks/03_customer_segmentation.ipynb) | LO2, LO3, LO4, LO6 |
| [8. Electricity demand](08-electricity-demand.md) | Forecasting | **Real**, `nepal_energy` | [Week 8, validation](../../week-08/notebooks/02_validation_and_bootstrap.ipynb) | LO2, LO3, LO4, LO6 |

## How to use a case

1. Read only **The problem** and **Available data**. Write down your own target, baseline and measure.
2. Compare your plan with the rest of the page.
3. Run the program and change one thing. Predict what will happen before you run it.
4. Answer one question from the last section. Any of them can grow into a coursework project. See the [project guidelines](../project-guidelines.md).

More cases: [global case studies](../global-case-studies/README.md) · [Week 11](../../week-11/README.md) · [Dataset catalogue](../../docs/dataset-catalog.md)
