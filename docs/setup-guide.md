# Setup guide

[Course home](../README.md)

Choose one route. All of them run the same notebooks.

| Route | Best for | Needs |
|---|---|---|
| [A. Google Colab](#route-a-google-colab) | Starting in one minute, or an older computer | A web browser and a Google account |
| [B. Your own computer](#route-b-your-own-computer) | Working offline, running the interactive labs | Python 3.10 to 3.13 and about 3 GB of free space |
| [C. VS Code](#route-c-vs-code) | Students who already use VS Code | Route B first |

No exercise needs a graphics card (GPU). Everything was tested on an ordinary processor.

## Route A: Google Colab

1. Open a week from the [course home page](../README.md#twelve-week-navigation).
2. Click **Launch** beside a notebook.
3. Run the first cell. It fetches the workshop code and data into Colab.
4. Run the other cells in order with `Shift+Enter`.

Colab forgets your changes when you close it. Choose **File > Save a copy in Drive** to keep your work.

## Route B: your own computer

**1. Install Python.** Get version 3.12 from [python.org](https://www.python.org/downloads/). On Windows, tick **Add Python to PATH** in the installer.

**2. Get the repository.** With Git:

```bash
git clone https://github.com/islington-college-ing/data-mining-and-machine-learning-workshop.git
cd data-mining-and-machine-learning-workshop
```

Without Git, press the green **Code** button on GitHub, choose **Download ZIP**, unzip it and open a terminal in that folder.

**3. Make a virtual environment.** This keeps the course packages apart from your other projects.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Your prompt now starts with `(.venv)`. Activate it again each time you open a new terminal.

**4. Install the packages.** This takes a few minutes, because TensorFlow is large.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**5. Check that it works.**

```bash
python -m pytest tests -k "not labs"
```

*Expected output:* a line that ends in `passed`.

**6. Start working.**

```bash
jupyter lab                                  # notebooks
streamlit run interactive-labs/app.py        # interactive labs
```

## Route C: VS Code

1. Do steps 1 to 4 of Route B.
2. In VS Code, install the **Python** and **Jupyter** extensions.
3. Open the repository folder with **File > Open Folder**.
4. Open any notebook, click **Select Kernel** at the top right, and choose `.venv`.

## Datasets

Most datasets are already in the repository. A few real ones download by themselves the first time you use them, then stay in `datasets/cache`:

```python
from dmml.datasets import load, describe

describe("german_credit")   # where it comes from and its licence
df = load("german_credit")  # downloads once, then works offline
```

To prepare for a room with no internet, run this once at home:

```bash
python -c "import sys; sys.path.insert(0, 'src'); from dmml.datasets import CATALOGUE, load, fashion_mnist; [load(n) for n in CATALOGUE]; fashion_mnist()"
```

The [dataset catalogue](dataset-catalog.md) lists every dataset and those that need a manual download.

## The exact versions we tested

`requirements.txt` accepts newer versions. If a new release breaks something, install the exact set that produced the saved outputs (Python 3.12):

```bash
python -m pip install -r requirements-lock.txt
```

## Troubleshooting

| Problem | What to do |
|---|---|
| `python` is not recognized (Windows) | Use `py` instead, or reinstall Python with **Add Python to PATH** ticked |
| PowerShell says running scripts is disabled | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again. It affects only that window. |
| `No matching distribution found for tensorflow` | Your Python is too new, too old or 32-bit. Use 64-bit Python 3.12. |
| TensorFlow will not install at all | Install the rest and use Colab for Weeks 4, 10 and 11. The other weeks need TensorFlow only in one Week 1 cell. |
| `No module named 'dmml'` | Run the notebook's first cell. It finds the workshop code. |
| `StopIteration` in the first cell | The notebook is outside the repository folder. Open it from inside the folder. |
| XGBoost on a Mac says `libomp` is missing | Run `brew install libomp` |
| `Could not download ...` | Check your connection. The message gives an address and a folder for saving the file by hand. |
| Training is very slow | Close other programs, or use Colab. If a small model takes minutes, set `OMP_NUM_THREADS=1` before you start Python. |
| `Unknown solver options: iprint` | Harmless. Your scikit-learn is older than your SciPy. Run `python -m pip install -U scikit-learn`. |
| Your numbers differ slightly from the saved ones | Normal. Library versions and processors differ. The conclusions should still hold. |

Still stuck? Write down the **full** error message and what you ran, then ask in class or open an issue on GitHub.
