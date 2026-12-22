# Dataset catalogue

[Course home](../README.md) · [Setup guide](setup-guide.md)

Load any dataset by name. `describe()` prints its source and licence.

```python
from dmml.datasets import load, describe

describe("nepal_loans")
df = load("nepal_loans")
```

> **Synthetic means invented.** The Nepal-context tables below come from a random number generator that we wrote. The names and scales look familiar, but no row is a real person, business or statistic. **Never quote a result from them as a fact about Nepal.**

## 1. Synthetic datasets, in the repository

The code is in [`synthetic.py`](../src/dmml/synthetic.py). The same seed always gives the same table, and the automated tests check that the files match the code.

| Name | About | Rows | Task | Target | Weeks |
|---|---|---:|---|---|---|
| `kathmandu_property` | Kathmandu Valley house prices | 1,500 | Regression | price_lakh | 3, 5, 8, 9 |
| `nepal_loans` | Retail loan applications | 4,000 | Classification | default | 1, 2, 3, 4, 5, 9, 11 |
| `nepal_students` | College student performance | 1,200 | Regression, classification | final_score, dropped_out | 1, 3, 5, 8, 9 |
| `nepal_retail_customers` | Retail shoppers | 900 | Clustering | true_segment (hidden answer) | 6, 9 |
| `nepal_baskets` | Supermarket receipts | 9,611 | Association rules | none | 7 |
| `wallet_transactions` | Mobile-wallet payments | 20,000 | Classification (rare class) | is_fraud | 1, 6, 8, 11 |
| `hotel_bookings` | Hotel bookings in tourist towns | 3,000 | Classification | cancelled | 2, 4, 5, 9, 11 |
| `hydropower_sensors` | Turbine sensor readings | 6,000 | Classification (rare class) | failure_within_7d | 6, 11 |
| `maize_yield` | Maize yield by farm plot | 1,000 | Regression | yield_t_ha | 3 |
| `product_ratings` | Online-shop product ratings | 4,349 | Recommendation | rating | 11 |

`gene_expression()` in the same file makes a table of 180 samples and 1,000 columns in memory, for Week 9. No CSV is stored.

**Known oddities, left in on purpose.** `nepal_loans` contains a few unrealistic rows, such as people whose years in work do not fit their age. Week 2 uses them for data-quality checks. The column `province` has **no effect** on default, so a model that uses it has found noise.

## 2. Real and published datasets

"Downloads once" means that `load()` fetches the file the first time and keeps it in `datasets/cache`.

| Name | About | Rows | Task | Source and licence | How you get it | Weeks |
|---|---|---:|---|---|---|---|
| `nepal_energy` | Electricity in Nepal and neighbouring countries, by year | 194 | Forecasting, exploration | Our World in Data, energy-data (built from Ember, Energy Institute and others). CC BY 4.0 (OWID); original providers' terms also apply | In the repository | 1, 8 |
| `california_housing` | California housing blocks, 1990 census | 20,640 | Regression | Pace and Barry (1997), StatLib; copy from Géron's handson-ml2 repository. Public census data; the repository that hosts the copy is Apache 2.0 | Downloads once | 2, 3, 6, 9 |
| `telco_churn` | Telco customer churn **(fictional company)** | 7,043 | Classification | IBM sample data (a fictional telecom company). Apache 2.0 (IBM repository) | Downloads once | 3, 4, 5, 6, 7, 11 |
| `german_credit` | German credit (Statlog) | 1,000 | Classification | Hofmann (1994), UCI Machine Learning Repository; readable copy from Machine-Learning-with-R-datasets. CC BY 4.0 (UCI) | Downloads once | 3, 8, 9, 11 |
| `groceries` | Groceries: one month of receipts from a German grocery outlet | 43,367 | Association rules | Hahsler, Hornik and Reutterer (2006), arules R package; copy from Machine-Learning-with-R-datasets. GPL-3 (arules package). Downloaded, not redistributed here. | Downloads once | 7 |
| `movie_sentences` | Sentence polarity v1.0: 10,662 movie-review sentences | 10,662 | Text classification | Pang and Lee (2005), distributed by NLTK. CC BY 4.0 | Downloads once | 9, 10, 11 |
| `mnist_small()` | 5,000 genuine MNIST digits, 28 x 28 pixels | 5,000 | Image classification | LeCun, Cortes and Burges; bundled with the mlxtend package | No download | 4, 9, 10 |
| `fashion_mnist()` | Zalando clothing pictures, 28 x 28 pixels | 70,000 | Image classification | Xiao, Rasul and Vollgraf (2017). MIT | Downloads once, about 30 MB | 9, 10, 11 |
| scikit-learn: breast cancer, digits, wine, iris | Small classics | 150 to 1,797 | Classification | Distributed with scikit-learn | No download | 1, 8, labs |

In the two receipt tables a row is one item sold: `groceries` holds 9,835 receipts and `nepal_baskets` holds 3,000.

### Warnings to repeat in your own work

- **`german_credit`: do not use it to study sex.** Its original coding is known to contain errors. In `personal_status`, single men and women who are not single share one code, so sex cannot be recovered. Bad loans were also heavily over-sampled, so 30% is not a real default rate. See Grömping (2019) and the corrected *South German Credit* version at UCI.
- **`telco_churn` describes an invented company.** IBM published it as a sample. Treat results as practice, not as evidence about telecoms.
- **`california_housing` is from 1990.** Its prices say nothing about today.
- **`groceries` receipts** have no customer, price or date.
- **`nepal_energy`** gives yearly totals, which hide the difference between the wet and the dry season.

Week 10 also uses `china.jpg`, a photograph that comes with scikit-learn (danielbuechele, CC BY 2.0).

## 3. Good datasets that need a manual download

The repository does **not** report results for these, because we have not run them.

| Dataset | Rows | Licence | Notes |
|---|---:|---|---|
| [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), UCI | 541,909 | CC BY 4.0 | Week 6 gives the loading steps. Free alternative here: `nepal_retail_customers` |
| [Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance), UCI | 649 | CC BY 4.0 | Portuguese schools. Alternative: `nepal_students` |
| [South German Credit (update)](https://archive.ics.uci.edu/dataset/573/south+german+credit+update), UCI | 1,000 | CC BY 4.0 | The corrected version of `german_credit` |
| Credit Card Fraud, Kaggle and ULB | See the case study | Check on Kaggle | Needs a free Kaggle account. [Steps](../capstone-projects/global-case-studies/02-credit-card-fraud.md). Alternative: `wallet_transactions` |
| AI4I 2020 Predictive Maintenance, UCI | 10,000 | CC BY 4.0 | [Steps](../capstone-projects/global-case-studies/03-predictive-maintenance.md). Alternative: `hydropower_sensors` |
| SMS Spam Collection, UCI | 5,574 | CC BY 4.0 | [Steps](../capstone-projects/global-case-studies/05-spam-detection.md). Alternative: `movie_sentences` |

## 4. Where to look for your coursework

| Source | What you will find | Before you use it |
|---|---|---|
| [Open Data Nepal](https://opendatanepal.com) | Hundreds of public datasets about Nepal | The site's licence statement is not consistent. Check each dataset's own page. |
| [National Statistics Office, census results](https://censusresults.nsonepal.gov.np/) | National Population and Housing Census 2021 | Read the definitions. Microdata has its own access rules. |
| [Nepal Rastra Bank](https://www.nrb.org.np/category/current-macroeconomic-situation/) | Reports on the economy and financial system, by fiscal year | Tables are often inside reports and need cleaning |
| [Department of Hydrology and Meteorology](https://www.dhm.gov.np/pages/how-to-request-data) | Weather and river data | Must be requested, so allow time |
| World Bank Open Data | Development indicators for most countries | CC BY 4.0 for most datasets |
| World Health Organization data | Health indicators | Read WHO's terms for datasets |
| UCI Machine Learning Repository | Hundreds of classic datasets | The licence is on each page |
| Kaggle, Google Dataset Search | Almost anything | Quality varies. Find the original source and licence. |

**Five questions before you choose:** Who collected it, and why? What does one row mean? May I use it? Who is missing from it? Is my target recorded **after** my features, so that nothing leaks?
