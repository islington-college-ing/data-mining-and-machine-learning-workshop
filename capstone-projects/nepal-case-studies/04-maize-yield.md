# Case study: predicting maize yield

> **Synthetic data.** The farm plots were invented by a program for teaching. Do not use the numbers as farming advice or as facts about Nepal.

**Task:** regression · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

A farmers' cooperative wants to estimate the maize harvest of each plot before it is cut. It also wants to know which plots may do badly, and what goes with a good yield.

## Why it matters

A good estimate helps with storage, transport and prices. It also helps an insurance or support programme to act early. A poor estimate leaves grain without storage, or trucks without grain.

## Available data

`load("maize_yield")`: 1,000 synthetic plots in three belts (Terai, Hill and Mountain). In a real project the hard part is the measurement. Yields are often remembered rather than weighed, and rain comes from a weather station that may be far from the field.

## Features and target

- **Target:** `yield_t_ha`, tonnes per hectare.
- **Features:** belt, altitude, season temperature, season rain, nitrogen, irrigation and improved seed.
- **Watch the timing.** Season rain is known only at the end. For a forecast in June you would have to use the rain so far.

## Suitable algorithms and why

- **Linear regression** as a base. It assumes that each extra kilogram of nitrogen adds the same amount, which is wrong for crops.
- **Quadratic features** can bend. Yield rises with nitrogen and then levels off, and it falls when it is too hot **or** too cold.
- **Gradient boosting** finds bends and combinations without being told, but it gives a stepped curve that is harder to explain.

## Implementation

Full version: [Week 3, polynomial regression](../../week-03/notebooks/02_polynomial_and_gradient_descent.ipynb), which uses the same data.

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from dmml.datasets import load

maize = load("maize_yield")
X, y = pd.get_dummies(maize.drop(columns="yield_t_ha"), dtype=float), maize["yield_t_ha"]
models = {
    "average yield": DummyRegressor(),
    "linear": LinearRegression(),
    "quadratic": make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), LinearRegression()),
    "boosting": GradientBoostingRegressor(learning_rate=0.05, n_estimators=200, random_state=42),
}
X = X.drop(columns="belt_Hill")  # one belt is enough as a reference
folds = KFold(5, shuffle=True, random_state=42)
for name, m in models.items():
    mae = -cross_val_score(m, X, y, cv=folds, scoring="neg_mean_absolute_error")
    r2 = cross_val_score(m, X, y, cv=folds, scoring="r2")
    print(f"{name:14} MAE {mae.mean():.3f} t/ha, R-squared {r2.mean():.3f}")
model = models["boosting"].fit(X, y)
plot = X.median().to_frame().T
for kg in (0, 40, 80, 120, 160):
    print(f"nitrogen {kg:3} kg/ha: predicted yield {model.predict(plot.assign(nitrogen_kg_ha=float(kg)))[0]:.2f} t/ha")
```

**Output when we ran it:**

```text
average yield  MAE 0.595 t/ha, R-squared -0.008
linear         MAE 0.360 t/ha, R-squared 0.622
quadratic      MAE 0.285 t/ha, R-squared 0.775
boosting       MAE 0.300 t/ha, R-squared 0.752
nitrogen   0 kg/ha: predicted yield 2.63 t/ha
nitrogen  40 kg/ha: predicted yield 2.87 t/ha
nitrogen  80 kg/ha: predicted yield 3.26 t/ha
nitrogen 120 kg/ha: predicted yield 3.46 t/ha
nitrogen 160 kg/ha: predicted yield 3.48 t/ha
```

## Evaluation measures

- **MAE** in tonnes per hectare. A farmer can understand "wrong by 0.3 tonnes".
- **R-squared**, the share of the variation that is explained.
- In a real project, test on a **new district** or a **new year**, never on plots mixed at random. Neighbouring plots share the same weather, so a random split is too easy.

## Results and interpretation

Guessing the average is wrong by about 0.60 t/ha. A straight-line model brings this down to 0.36, and the quadratic model to 0.29. Boosting is close behind at 0.30. A model whose shape fits the subject can beat a more powerful one that must discover the shape. Part of the error can never be removed, because the generator adds random noise.

The last lines show the predicted yield of one typical plot as nitrogen increases. The gain from 40 to 80 kg/ha is about 0.4 t/ha. From 120 to 160 it is almost nothing.

**This is not yet advice.** The model describes a pattern. In real data, farmers who use more fertilizer may also have better land and more money. Only a field trial can show what the fertilizer itself does.

## Limitations

- The rule behind the data is quadratic because **we wrote it that way**. That is why the quadratic model wins.
- Soil type, pests, planting date and variety are missing.
- There is one season only, so nothing can be said about dry years.

## Ethical and commercial risks

- **Who is measured?** Small, remote and women-run farms are often missing from records. A model built without them serves them badly.
- **Power.** A buyer who knows the harvest before the farmers do can push prices down. Share the forecast with both sides.
- **Harm from bad advice.** Too much fertilizer wastes money and pollutes water.
- **Commercial:** an insurer that pays by predicted yield will face angry farmers in the years when the model is wrong.

## Possible deployment

Give forecasts for a group of plots, with a range and not one number. Send them by text message in the local language, through people whom farmers trust. Compare with weighed harvests each year and refit.

## Questions to extend it

1. Hide one belt from training and test on it. How much worse is the model?
2. Predict only with facts known at planting time. What is lost?
3. If maize sells for Rs 40 per kg and nitrogen costs Rs 150 per kg (both assumed), how much nitrogen gives the best profit according to the model?
