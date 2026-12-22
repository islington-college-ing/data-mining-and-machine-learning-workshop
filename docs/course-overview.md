# Course overview

[Course home](../README.md) · [Learning Outcomes](learning-outcomes.md) · [Curriculum map](curriculum-map.md)

## The module

| | |
|---|---|
| **Module** | Data Mining and Machine Learning, CC7184NI |
| **Programme** | MSc in Information Technology, Islington College |
| **Level** | 7 (Master's) |
| **Credits** | 20, or 200 hours of learning |
| **Teaching** | 12 weeks: a 2-hour lecture and a 2-hour workshop each week |
| **Assessment** | Coursework 50% (Week 13) and an unseen examination 50% (Week 15) |

## How your 200 hours are planned

| Activity | Hours |
|---|---:|
| Lectures and workshops | 48 |
| Independent study | 100 |
| Preparing and doing assessments | 52 |

That leaves about 8 hours of independent study for each taught week. One way to spend them:

| Activity | Hours |
|---|---:|
| Read the lecture notes before class | 1.5 |
| Finish the notebooks and change the parameters | 2.5 |
| Exercises, then the solutions | 2 |
| Interactive lab | 0.5 |
| Core textbook and one paper | 1.5 |

## The learning path in every week

```mermaid
flowchart LR
    A["Theory"] --> B["Mathematics"] --> C["Algorithm"] --> D["Python"] --> E["Visualization"] --> F["Experiment"] --> G["Evaluation"] --> H["Real application"] --> I["Critical analysis"]
```

## How the weeks build on each other

```mermaid
flowchart TD
    W1["1. Introduction"] --> W2["2. CRISP-DM"]
    W2 --> W3["3. Regression"]
    W3 --> W4["4. Neural networks"]
    W3 --> W5["5. Trees and ensembles"]
    W2 --> W6["6. Clustering"]
    W2 --> W7["7. Association rules"]
    W3 --> W8["8. Evaluation"]
    W5 --> W8
    W8 --> W9["9. Dimensionality reduction"]
    W4 --> W10["10. Deep learning"]
    W8 --> W10
    W9 --> W11["11. State of the art"]
    W10 --> W11
    W6 --> W12["12. Capstone"]
    W7 --> W12
    W11 --> W12
```

## What you need to know already

- Basic programming in any language. Week 1 introduces the Python tools.
- School algebra, and a willingness to follow short calculations. Every formula is explained with numbers.

You do not need earlier experience with machine learning.

## For lecturers

- Each week's **workshop guide** is a two-hour plan with checkpoints and expected outputs.
- **Solutions** are public in this repository. For graded work, set your own questions or change the datasets with a new random seed in `src/dmml/synthetic.py`.
- The [curriculum map](curriculum-map.md) records where the module's planning documents differ and what was decided.
- The [implementation tracker](implementation-tracker.md) lists what has been tested and what has not.
