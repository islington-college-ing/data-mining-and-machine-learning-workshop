# Week 12: Integration, capstone and coursework

[Course home](../README.md) · Previous: [Week 11](../week-11/README.md)

**In one line:** join everything you have learned in one project, from the first question to a working application, and prepare for the assessments.

**Learning Outcomes:** LO1, LO2, LO3, LO4, LO5, LO6

## Do it in this order

| Step | What | Time |
|---:|---|---:|
| 1 | Read the [lecture notes](lecture-notes.md) | 90 min |
| 2 | Follow the [workshop guide](workshop-guide.md) with the notebooks below | 2 h |
| 3 | Read the [project guidelines](../capstone-projects/project-guidelines.md) and choose a [case study](../capstone-projects/nepal-case-studies/README.md) or your own idea | 40 min |
| 4 | Try the [exercises](exercises/exercises.md) | 2 h |
| 5 | Check the [solutions](solutions/solutions.ipynb) | 30 min |
| 6 | Do the [practice paper](../resources/practice-questions.md#practice-paper) by hand | 2 h |

## Notebooks

**In class:** the lecturer uses the [Week 12 lab slides](../slides/week-12-lab-integration-capstone-and-coursework.pptx), with each step to follow.

| Notebook | What you do | Open in Colab |
|---|---|---|
| [1. Capstone template](notebooks/01_capstone_template.ipynb) | Copy it, and replace each marked part with your own project | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-12/notebooks/01_capstone_template.ipynb) |
| [2. Worked capstone](notebooks/02_worked_capstone.ipynb) | Follow one complete project, with its surprises and its limits | [Launch](https://colab.research.google.com/github/islington-college-ing/data-mining-and-machine-learning-workshop/blob/main/week-12/notebooks/02_worked_capstone.ipynb) |

## The example application

A receptionist enters a booking and sees the chance of cancelling, the expected gain from a call and the main reasons. Run it from the top folder of the repository:

```bash
streamlit run week-12/app/app.py
```

The code is in [`app/app.py`](app/app.py). It is short, so read it before you write your own.

## Assessment support

- [Assessment guide](../docs/assessment-guide.md): problem, question, dataset, literature, method, comparison, risks, report and demonstration
- [Project guidelines](../capstone-projects/project-guidelines.md): steps, self-assessment sheet and peer feedback form
- [Practice questions](../resources/practice-questions.md): quick questions, calculations, a practice paper and answers

## Topics covered

Integration of the module · choosing a method · CRISP-DM with loops · research questions · combining techniques · ablation · fair comparison · expected gain · policies · sensitivity analysis · planning an experiment · reproducibility · applications · commercial risk · ethics · report writing · presentations · peer feedback · examination technique

## Datasets

`hotel_bookings` and `nepal_students` (both **synthetic**). See the [dataset catalogue](../docs/dataset-catalog.md).
