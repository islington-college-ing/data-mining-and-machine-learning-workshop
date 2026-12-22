"""Open every lab, move every control and check that the page really changes."""

import json

import pytest
from streamlit.testing.v1 import AppTest

from dmml.paths import ROOT

LABS = sorted(p.parent.name for p in (ROOT / "interactive-labs").glob("*/app.py"))


def open_lab(name):
    at = AppTest.from_file(str(ROOT / "interactive-labs" / name / "app.py"), default_timeout=90).run()
    assert not at.exception, at.exception
    return at


def picture(at):
    """Everything the student can see, apart from the controls themselves."""
    seen = [(m.label, m.value) for m in at.metric if "time" not in m.label]
    seen += [d.value.to_json() for d in at.dataframe]
    seen += [e.proto.spec for e in at.get("plotly_chart")]
    return json.dumps(seen, default=str)


def controls(at):
    for kind in ("slider", "select_slider", "selectbox", "radio", "toggle", "number_input", "multiselect"):
        for i, widget in enumerate(getattr(at, kind)):
            yield kind, i, widget


def move(kind, widget):
    if kind in ("selectbox", "radio", "select_slider"):
        options = list(widget.options)
        # options are shown as text, so find the current one by position
        now = widget.index if kind != "select_slider" else options.index(str(widget.value))
        target = now + 1 if now + 1 < len(options) else now - 1
        if kind == "select_slider":
            widget.set_value(type(widget.value)(options[target]))
        else:
            widget.select_index(target) if kind == "selectbox" else widget.set_value(options[target])
    elif kind == "toggle":
        widget.set_value(not widget.value)
    elif kind == "multiselect":
        widget.set_value(widget.value[:1])
    elif kind == "number_input":
        widget.set_value(widget.value + 5)
    else:
        low, high = widget.min, widget.max
        widget.set_value(low if widget.value - low > high - widget.value else high)


@pytest.mark.parametrize("name", LABS)
def test_every_control_changes_the_page(name):
    start = open_lab(name)
    before, dead = picture(start), []
    assert picture(open_lab(name)) == before, "the page is not repeatable, so this test would prove nothing"
    total = 0
    for kind, i, widget in controls(start):
        at = open_lab(name)
        move(kind, getattr(at, kind)[i])
        at.run()
        if at.button:
            at.button[0].click().run()
        assert not at.exception, (widget.label, at.exception)
        total += 1
        if picture(at) == before:
            dead.append(f"{kind}: {widget.label}")
    print(f"{name}: {total} controls moved")
    assert not dead, dead


CHOICES = [
    ("regression", "Dataset"),
    ("regression", "Regression model"),
    ("classification", "Dataset"),
    ("classification", "Model A"),
    ("neural-networks", "Dataset"),
    ("neural-networks", "Activation function"),
    ("neural-networks", "Optimizer"),
    ("clustering", "Dataset"),
    ("clustering", "Algorithm"),
    ("association-rules", "Transactions"),
    ("dimensionality-reduction", "Dataset"),
    ("model-evaluation", "Dataset"),
]


@pytest.mark.parametrize(("name", "label"), CHOICES)
def test_every_choice_works_with_its_own_controls(name, label):
    """Try every option of a list, and every control that only it brings up."""
    first = open_lab(name)
    usual = {w.label for _, _, w in controls(first)}
    options = next(s for s in first.selectbox if s.label == label).options
    for option in options:
        if "downloads" in option:
            continue

        def choose(option=option):
            at = open_lab(name)
            next(s for s in at.selectbox if s.label == label).set_value(option)
            at.run()
            if at.button:
                at.button[0].click().run()
            assert not at.exception, (option, at.exception)
            return at

        at = choose()
        before = picture(at)
        extra = [(kind, i, w.label) for kind, i, w in controls(at) if w.label not in usual]
        for kind, i, text in extra:
            at = choose()
            move(kind, getattr(at, kind)[i])
            at.run()
            if at.button:
                at.button[0].click().run()
            assert not at.exception, (option, text, at.exception)
            assert picture(at) != before, f"{option}: {text} does nothing"


def test_home_page_opens():
    at = AppTest.from_file(str(ROOT / "interactive-labs" / "app.py"), default_timeout=60).run()
    assert not at.exception


@pytest.mark.parametrize("name", LABS)
def test_lab_runs_inside_the_main_app(name):
    """The main app sets the page up first, then runs the lab in the same script."""
    lab = ROOT / "interactive-labs" / name / "app.py"
    script = f"import runpy\nimport streamlit as st\nst.set_page_config(page_title='x', layout='wide')\nrunpy.run_path({str(lab)!r}, run_name='__main__')\n"
    at = AppTest.from_string(script, default_timeout=90).run()
    assert not at.exception, at.exception
    assert at.metric or at.dataframe


def test_capstone_application():
    at = AppTest.from_file(str(ROOT / "week-12" / "app" / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    before = at.metric[0].value
    next(s for s in at.selectbox if s.label == "Deposit paid").set_value("Full").run()
    assert int(at.metric[0].value.rstrip("%")) < int(before.rstrip("%"))
    next(n for n in at.number_input if n.label == "Days booked ahead").set_value(400).run()
    assert at.warning, "values outside the training data should raise a warning"
