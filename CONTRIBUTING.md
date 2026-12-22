# How to contribute

[Course home](README.md)

Thank you for helping. Corrections from students are as welcome as new material from lecturers.

## Report a mistake

Open an **issue** on GitHub and say:

1. which file and section,
2. what is wrong,
3. what you expected, and
4. for code: the full error message, and whether you used Colab or your own computer.

Do not post personal data or coursework solutions.

## Suggest a change

1. Fork the repository, or make a branch if you have access.
2. Make **one** change at a time.
3. Run the checks below.
4. Open a pull request and explain the reason in two or three sentences.

## Rules for content

- **Simple English.** Short sentences. Explain each technical word and abbreviation the first time.
- **Nothing invented.** Every number must come from code that you ran. Every source must exist, and you must have checked it.
- **Synthetic data is always labelled synthetic**, in the file, the notebook and the text.
- **Check the licence** before you add a dataset, a picture or a text. Add it to the [dataset catalogue](docs/dataset-catalog.md).
- **Keep the structure.** Notes have 22 sections and weekly notebooks have 10. The checker looks for them.
- **No ready-made coursework.** Give guidance, templates and examples.

## Rules for code

- Put code that several notebooks use in `src/dmml`, with a test in `tests`.
- Fix random seeds, so that others get the same result.
- Keep every preparation step inside a pipeline.
- A notebook must run on an ordinary laptop in about two minutes, without a graphics card.
- Save notebooks **with** their outputs, after you run them from top to bottom.

## Checks

```bash
python -m pip install pytest ruff
python -m pytest tests -k "not labs"      # algorithms and datasets
python -m pytest tests/test_labs.py       # every control in every lab, a few minutes
python tools/check_content.py             # links, structure and notebooks
ruff check src interactive-labs tests tools week-12/app
```

More detail is in [tools](tools/README.md).

## Contact

Maintainer: **Er. Prabin Silwal**, Islington College. Please use GitHub issues, so that everyone can see the answer.
