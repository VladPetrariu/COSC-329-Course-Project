"""Tests for the typing robot, the charts, and their committed results (Step 6)."""

import csv

import pytest

from data.dataset import RAW_DIR, load_split, read_source
from editor.suggester import CHOICES
from evaluation import plots
from evaluation.run_eval import RESULTS_DIR
from evaluation.simulate_typing import LINES_PER_FILE, first_lines, pick_files, simulate
from models.tokenize_code import split_partial_word

HAVE_RAW = RAW_DIR.is_dir() and any(RAW_DIR.iterdir())
needs_raw = pytest.mark.skipif(not HAVE_RAW, reason="run data/fetch_data.py first")


class FakeSuggester:
    """Suggests fixed words, shown when the editor would show a list."""

    def __init__(self, words):
        self.words = words

    def suggest(self, text_before_cursor):
        prefix, partial = split_partial_word(text_before_cursor)
        if not (partial or prefix.endswith(".")):
            return partial, []
        return partial, [w for w in self.words if w.startswith(partial) and w != partial]


# --- typing robot ------------------------------------------------------------

def test_robot_counts_keystrokes():
    code = "result = compute()\nreturn result\n"   # 33 characters, 25 of them in words
    stats = simulate(code, FakeSuggester(["result", "return"]))
    # result: "r" + Tab (2 keys). compute: never suggested (7). return: "r" + Down + Tab (3).
    # result: "r" + Tab (2). Everything else: 8 characters typed by hand.
    assert stats.characters == 33 and stats.word_characters == 25
    assert stats.keystrokes == 8 + 2 + 7 + 3 + 2
    assert stats.saved == 11
    assert (stats.words, stats.accepted, stats.accepted_first) == (4, 3, 2)
    assert stats.mean_letters_before_accept == 1


def test_robot_only_accepts_when_it_saves_keys():
    # Right after ".", a two-letter word can be accepted with one Tab.
    assert simulate("x.ab\n", FakeSuggester(["ab"])).saved == 1
    # Elsewhere a list only appears after the first letter: accepting "ab" then saves nothing.
    assert simulate("ab = 1\n", FakeSuggester(["ab"])).saved == 0


def test_first_lines():
    assert first_lines("a\nb\nc\n", 2) == "a\nb\n"


@needs_raw
def test_robot_files_are_picked_the_same_way_every_time():
    files = pick_files(load_split("test"))
    assert files == pick_files(load_split("test")) and len(files) == 10
    assert all(read_source(f).count("\n") >= LINES_PER_FILE for f in files)


def test_committed_robot_results():
    with open(RESULTS_DIR / "typing_simulation.csv", newline="", encoding="utf-8") as f:
        rows = {r["model"]: r for r in csv.DictReader(f)}
    assert set(rows) == {c.label for c in CHOICES}
    for r in rows.values():
        assert int(r["keystrokes_saved"]) == int(r["characters"]) - int(r["keystrokes"])
    best = max(rows.values(), key=lambda r: float(r["saved_word_share"]))
    assert best["model"] == CHOICES[0].label  # the AST model, the editor's default


# --- charts ------------------------------------------------------------------

def test_charts_are_drawn(tmp_path):
    plots.main(tmp_path)
    for name in plots.CHARTS:
        data = (tmp_path / name).read_bytes()
        assert data.startswith(b"\x89PNG") and len(data) > 10_000


def test_keyword_and_name_accuracy_match_the_readme():
    with open(RESULTS_DIR / "ast_predictions.csv", newline="", encoding="utf-8") as f:
        preds = list(csv.DictReader(f))
    keywords, names = plots.keyword_name_accuracy(preds, "file_names+syntax_check")
    assert round(keywords, 3) == 0.462 and round(names, 3) == 0.298


def test_axis_end_leaves_room_for_labels():
    assert plots._axis_top([0.532]) == 0.7
    assert plots._axis_top([0.34]) == 0.5
