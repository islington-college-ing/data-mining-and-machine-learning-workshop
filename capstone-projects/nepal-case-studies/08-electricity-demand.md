# Case study: electricity demand in Nepal

> **Real data.** Yearly figures for Nepal from Our World in Data's energy dataset (CC BY 4.0), which is built from Ember, the Energy Institute and other sources. The forecasts are a classroom exercise and not an official projection.

**Task:** time-series forecasting · **Learning Outcomes:** LO2, LO3, LO4, LO6

## The problem

How much electricity will the country need next year, and in five years? Planners must decide long before, because dams and power lines take years to build.

## Why it matters

Too little supply means power cuts and imports. Too much means costly plants that earn nothing. Even a small percentage error is a lot of energy: 1 TWh is one billion units on household bills.

## Available data

`load("nepal_energy")` holds electricity demand for Nepal from 2000 to 2024: **25 numbers**. This is the most important fact in the case. With 25 numbers, a complex model would only memorize.

Yearly totals also hide the season. Rivers are full in the monsoon and low in winter, so a yearly balance can look fine while winter is short of power.

## Features and target

- **Target:** `electricity_demand` in TWh.
- **Feature:** only the year. Population and GDP are in the table, but to use them for a forecast you must first forecast **them**. The last two GDP values are also missing.

## Suitable algorithms and why

| Method | Idea |
|---|---|
| **Same as last year** | The baseline that every forecast must beat |
| **Last value + recent change** | Adds the average yearly change of the last five years |
| **Straight line** | The same number of TWh is added each year |
| **Constant % growth** | A straight line on the logarithm: the same **percentage** each year |

A recurrent network from Week 10 is not suitable. It needs hundreds of points or more.

## Implementation

Related notebooks: [Week 1, Python tools and EDA](../../week-01/notebooks/01_introduction_and_eda.ipynb) plots this data, and [Week 8, validation](../../week-08/notebooks/02_validation_and_bootstrap.ipynb) explains splits that respect time.

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import numpy as np
from dmml.datasets import load
from dmml.evaluate import regression_scores

energy = load("nepal_energy")
nepal = energy[(energy["country"] == "Nepal") & energy["electricity_demand"].notna()].set_index("year")["electricity_demand"]
print(f"{len(nepal)} years, {nepal.index.min()} to {nepal.index.max()}")


def naive(t, y, future):
    return np.full(len(future), y[-1])


def linear(t, y, future):
    return np.polyval(np.polyfit(t, y, 1), future)


def growth(t, y, future):
    return np.exp(np.polyval(np.polyfit(t, np.log(y), 1), future))


def drift(t, y, future):  # last value plus the average yearly change of the last five years
    return y[-1] + (y[-1] - y[-6]) / 5 * (future - t[-1])


methods = {"same as last year": naive, "last value + recent change": drift, "straight line": linear, "constant % growth": growth}
t, y = nepal.index.to_numpy(float) - 2000, nepal.to_numpy()
print("\nOne split: learn from 2000-2019, forecast 2020-2024")
for name, f in methods.items():
    s = regression_scores(y[t > 19], f(t[t <= 19], y[t <= 19], t[t > 19]))
    print(f"{name:27} MAE {s['mae']:.2f} TWh")
print("\nRolling test: forecast one year ahead, for each year from 2012")
for name, f in methods.items():
    e = [abs(f(t[:i], y[:i], t[i : i + 1])[0] - y[i]) for i in range(12, len(t))]
    print(f"{name:27} MAE {np.mean(e):.2f} TWh, worst year {np.max(e):.2f}")
print("\nForecast for 2025 and 2026:", {name: f(t, y, np.array([25.0, 26.0])).round(1).tolist() for name, f in methods.items()})
```

**Output when we ran it:**

```text
25 years, 2000 to 2024

One split: learn from 2000-2019, forecast 2020-2024
same as last year           MAE 2.73 TWh
last value + recent change  MAE 1.17 TWh
straight line               MAE 2.47 TWh
constant % growth           MAE 0.78 TWh

Rolling test: forecast one year ahead, for each year from 2012
same as last year           MAE 0.61 TWh, worst year 1.73
last value + recent change  MAE 0.46 TWh, worst year 1.35
straight line               MAE 1.05 TWh, worst year 2.67
constant % growth           MAE 0.52 TWh, worst year 1.43

Forecast for 2025 and 2026: {'same as last year': [11.0, 11.0], 'last value + recent change': [11.7, 12.3], 'straight line': [10.7, 11.1], 'constant % growth': [13.0, 14.0]}
```

## Evaluation measures

- **MAE in TWh**, because planners think in TWh.
- **Time-ordered tests only.** A random split would use 2022 to "predict" 2021, which is cheating.
- **A rolling test:** stand in 2011 and forecast 2012, then stand in 2012 and forecast 2013, and so on. It gives 13 small tests instead of one.

## Results and interpretation

The two tests choose **different winners**.

- On the single split, constant growth is best, with an error of 0.78 TWh. The straight line is far behind and hardly better than repeating the 2019 value.
- On the rolling test for one year ahead, "last value + recent change" is best (0.46 TWh), and constant growth comes second (0.52). The straight line is now worse than the naive baseline, because it does not start from the latest value.

With so few years, one split can crown a lucky method. The rolling test is the safer guide for next year. No method is good in every year: even the best was once wrong by 1.35 TWh.

Look at the last line. For 2025 the four methods say anything from 10.7 to 13.0 TWh. The growth curve starts well above the real value for 2024 (11.03), because demand hardly changed from 2022 to 2024. This spread is an honest picture of how little 25 numbers can tell us.

## Limitations

- A trend knows nothing about **why**. It cannot see a new factory, electric cooking, a price change or a pandemic.
- Demand that was never served, during power cuts, is not in the figures.
- Statistics for recent years are often revised later.

## Ethical and commercial risks

- **Self-serving forecasts.** A high forecast helps someone who wants to sell a power plant. Publish the method and all the alternatives, not only the preferred line.
- **Who is left out?** National totals hide villages with weak or no supply.
- **Commercial:** a power plant is paid for over decades. A forecast that is a little wrong each year becomes very wrong in twenty.

## Possible deployment

Use it as a sanity check beside a detailed study, not as the plan. Report a range from several methods. Update it when each new year is published, and keep the old forecasts, so that everyone can see how good they were.

## Questions to extend it

1. Predict demand **per person** and multiply by population. Is it better?
2. Repeat the test for Bangladesh and Sri Lanka, which are in the same table. Does the same method win?
3. What monthly data would you ask for, and which question could you then answer?
