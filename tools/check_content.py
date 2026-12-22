"""Check links, structure and notebook hygiene.

    python tools/check_content.py            whole repository
    python tools/check_content.py week-03    one folder

Checks that every relative link and heading anchor exists, every Colab link
matches its notebook, every week has its files and sections, and every notebook
was run in order without errors. It does not visit external websites.
"""

import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
REPO = "islington-college-ing/data-mining-and-machine-learning-workshop"
COLAB = f"https://colab.research.google.com/github/{REPO}/blob/main/"
SECTIONS = [
    "Learning objectives", "Introduction", "Why the topic matters", "Key terminology", "Theoretical explanation",
    "Mathematical foundations", "Important formulas", "Step-by-step numerical examples", "Algorithm explanation",
    "Algorithm pseudocode", "Python implementation", "Visual illustrations", "Real-world case study",
    "Dataset explanation", "Practical exercises", "Expected learning outcomes", "Common mistakes", "Limitations",
    "Critical discussion", "Summary", "Further reading", "Self-assessment questions",
]  # fmt: skip
WEEK_FILES = ["README.md", "lecture-notes.md", "workshop-guide.md", "exercises/exercises.md", "solutions/solutions.ipynb"]
LEVELS = ["## Beginner", "## Intermediate", "## Advanced", "## Independent challenge", "## Exam-style"]
problems = []


def slug(heading: str) -> str:
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", text.replace("`", "")).replace(" ", "-")


def text_of(path: Path) -> str:
    if path.suffix == ".ipynb":
        nb = nbformat.read(path, as_version=4)
        return "\n\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    return path.read_text()


def anchors(path: Path) -> set[str]:
    text = re.sub(r"```.*?```", "", text_of(path), flags=re.S)
    seen, out = {}, set()
    for h in re.findall(r"^#{1,6}\s+(.+?)\s*#*$", text, flags=re.M):
        s = slug(h)
        out.add(s if s not in seen else f"{s}-{seen[s]}")
        seen[s] = seen.get(s, 0) + 1
    return out


def check_links(path: Path) -> int:
    text = re.sub(r"```.*?```", "", text_of(path), flags=re.S)
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    for link in links:
        if link.startswith(COLAB):
            if not (ROOT / link[len(COLAB) :]).exists():
                problems.append(f"{path}: Colab link to a missing notebook: {link}")
            continue
        if re.match(r"[a-z]+:", link):
            continue
        target, _, anchor = link.partition("#")
        file = (path.parent / target).resolve() if target else path
        if not file.exists():
            problems.append(f"{path}: broken link {link}")
        elif anchor and file.suffix in (".md", ".ipynb") and anchor not in anchors(file):
            problems.append(f"{path}: no heading for {link}")
    return len(links)


def check_notebook(path: Path) -> None:
    nb = nbformat.read(path, as_version=4)
    rel = path.relative_to(ROOT).as_posix()
    if COLAB + rel not in nb.cells[0].source:
        problems.append(f"{path}: Colab badge does not match this path")
    code = [c for c in nb.cells if c.cell_type == "code"]
    if path.name == "labs_in_colab.ipynb":  # needs Google Colab, so it has no saved run
        return
    if [c.execution_count for c in code] != list(range(1, len(code) + 1)):
        problems.append(f"{path}: not run from top to bottom")
    if any(o.output_type == "error" for c in code for o in c.outputs):
        problems.append(f"{path}: contains an error output")
    if any(o.get("name") == "stderr" for c in code for o in c.outputs):
        problems.append(f"{path}: contains warnings (stderr output)")
    if path.stat().st_size > 3_000_000:
        problems.append(f"{path}: larger than 3 MB")
    if path.parent.name == "notebooks" and "week-12" not in rel:
        headings = re.findall(r"^## (\d+)\.", text_of(path), flags=re.M)
        if headings != [str(i) for i in range(1, 11)]:
            problems.append(f"{path}: expected sections 1 to 10, found {headings}")


def check_week(folder: Path) -> None:
    for name in WEEK_FILES:
        if not (folder / name).exists():
            problems.append(f"{folder}: missing {name}")
    if not list((folder / "notebooks").glob("*.ipynb")):
        problems.append(f"{folder}: no notebooks")
    notes = folder / "lecture-notes.md"
    if notes.exists():
        found = re.findall(r"^## (\d+)\. (.+)$", notes.read_text(), flags=re.M)
        for i, title in enumerate(SECTIONS):
            if i >= len(found) or not found[i][1].startswith(title) or found[i][0] != str(i + 1):
                problems.append(f"{notes}: section {i + 1} should start with '{title}'")
                break
    ex = folder / "exercises/exercises.md"
    if ex.exists():
        problems.extend(f"{ex}: missing '{level}'" for level in LEVELS if level not in ex.read_text())


if __name__ == "__main__":
    where = ROOT / (sys.argv[1] if len(sys.argv) > 1 else ".")
    skip = {".git", ".venv", "venv", "cache", ".ipynb_checkpoints", "node_modules"}
    files = [p for p in sorted(where.rglob("*")) if p.suffix in (".md", ".ipynb") and not skip & set(p.relative_to(ROOT).parts)]
    total = sum(check_links(p) for p in files)
    for p in files:
        if p.suffix == ".ipynb":
            check_notebook(p)
    weeks = [where] if where.name.startswith("week-") else sorted(where.glob("week-*"))
    for folder in weeks:
        check_week(folder)
    print(f"Checked {len(files)} files, {total} links and {len(weeks)} weeks: {len(problems)} problem(s)")
    for p in problems:
        print(" -", str(p).replace(str(ROOT) + "/", ""))
    sys.exit(bool(problems))
