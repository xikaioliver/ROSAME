"""The user guide's first example runs as written and prints what the guide shows."""
import contextlib
import io
import re
import warnings
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "user_guide.md"


def test_getting_started_example_prints_what_the_guide_shows(tmp_path, monkeypatch):
    text = GUIDE.read_text()
    section = text[text.index("## 1. Getting started"):text.index("## 2. Concepts")]
    blocks = re.findall(r"```(\w*)\n(.*?)```", section, re.S)        # (language, text), in order
    i = next(k for k, (lang, _) in enumerate(blocks) if lang == "python")
    code, shown = blocks[i][1], blocks[i + 1][1]
    monkeypatch.chdir(tmp_path)
    out = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(out):
        warnings.simplefilter("ignore")
        exec(compile(code, "user guide, section 1", "exec"), {})
    assert out.getvalue() == shown
    assert (tmp_path / "learned.pddl").read_text().startswith("(define (domain switches)")
