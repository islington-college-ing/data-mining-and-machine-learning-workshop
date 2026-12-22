# Tools for maintainers

Run these from the top folder of the repository.

| Command | What it does | Time |
|---|---|---|
| `python -m pytest tests -k "not labs"` | Checks the algorithms against scikit-learn and mlxtend, and the datasets against their generators | seconds |
| `python -m pytest tests/test_labs.py` | Opens every lab and moves every control | 3 to 4 minutes |
| `python tools/check_content.py` | Checks links, anchors, Colab addresses, weekly structure and saved outputs | seconds |
| `python tools/run_notebooks.py week-03` | Runs one week's notebooks and saves the outputs. Leave out the week to run them all. | 1 to 5 minutes a week |
| `python tools/build_datasets.py` | Rebuilds the CSV files | seconds, plus one download |
