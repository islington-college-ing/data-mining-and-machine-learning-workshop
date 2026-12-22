"""Run notebooks from top to bottom and save their outputs.

    python tools/run_notebooks.py                 every notebook
    python tools/run_notebooks.py week-03         one week
    python tools/run_notebooks.py --check         run, but do not save

Exits with an error if any cell fails.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def tidy(nb):
    """Drop run times and other details that change on every run."""
    for cell in nb.cells:
        cell.metadata.pop("execution", None)
    nb.metadata.pop("widgets", None)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}


def run(path: Path, save: bool) -> bool:
    nb = nbformat.read(path, as_version=4)
    start = time.time()
    try:
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    except CellExecutionError as err:
        print(f"FAIL {path.relative_to(ROOT)}\n{str(err)[-1500:]}")
        return False
    if save:
        tidy(nb)
        nbformat.write(nb, path)
    print(f"ok   {path.relative_to(ROOT)}  {time.time() - start:.0f}s", flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("where", nargs="*", default=["."])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    paths = []
    for where in args.where:
        target = ROOT / where
        paths += [target] if target.suffix == ".ipynb" else sorted(target.glob("**/*.ipynb"))
    # labs_in_colab.ipynb works only inside Google Colab
    paths = [p for p in paths if p.name != "labs_in_colab.ipynb" and ".ipynb_checkpoints" not in p.parts and "venv" not in str(p.relative_to(ROOT))]
    results = [run(p, not args.check) for p in paths]
    print(f"{sum(results)} of {len(results)} notebooks ran without errors")
    sys.exit(not all(results))
