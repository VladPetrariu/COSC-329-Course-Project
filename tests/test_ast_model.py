"""Tests for the AST model and its committed results (Step 5)."""

import csv

import pytest

from evaluation.prediction_points import load_points
from evaluation.run_eval import AST_VARIANTS, RESULTS_DIR
from evaluation.tune_ast import best_weight, validation_split
from models.ast_model import (
    LOCAL_WEIGHT,
    ASTModel,
    file_names,
    file_probabilities,
    fits_syntax,
)


def read_csv(name):
    with open(RESULTS_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --- syntax check ------------------------------------------------------------

@pytest.mark.parametrize("prefix, word", [
    ("x = os.", "path"),
    ("foo(", "bar"),                      # unclosed bracket: the error is after the word
    ("def f(self):\n    ", "return"),
    ("if x:\n    y\n", "else"),
    ("for x ", "in"),
    ("import ", "os"),
])
def test_valid_words_pass_the_syntax_check(prefix, word):
    assert fits_syntax(prefix, word)


@pytest.mark.parametrize("prefix, word", [
    ("x = os.", "class"),
    ("self.", "return"),
    ("for x ", "self"),
    ("import ", "if"),
    ("", "return"),                       # return outside a function
    ("y = 2\n", "return"),                # ... reported at line 1, not at the word
    ("x = 1\n", "else"),                  # else without an if
    ("for i in x:\n    pass\n", "break"),  # break outside a loop
])
def test_invalid_words_fail_the_syntax_check(prefix, word):
    assert not fits_syntax(prefix, word)


# --- names from the syntax tree -------------------------------------------

CODE = (
    "import os\n"
    "from a import b as c\n"
    "class K:\n"
    "    size = 3\n"
    "    def __init__(self, path, *args, key=1):\n"
    "        self.path = path\n"
    "        for i, j in x: pass\n"
    "        with open(p) as fh: pass\n"
    "        total = 0\n"
)


def test_file_names_finds_definitions():
    names = file_names(CODE)
    assert set(names.names) == {"os", "c", "K", "self", "path", "args", "key", "i", "j", "fh", "total"}
    assert set(names.attributes) == {"size", "__init__", "path"}  # class variable, method, self.path
    assert names.names["path"] == 3                               # parameter, self.path, = path
    assert "open" not in names.names and "x" not in names.names   # used, never defined


def test_file_names_remembers_the_cursor_context():
    assert file_names(CODE).last == ("<NUM>", "<NEWLINE>")
    assert file_names("x = foo(").last == ("foo", "(")


def test_file_probabilities_prefer_names_seen_after_the_same_tokens():
    # print( was followed by a before, so a is the only candidate there.
    assert file_probabilities(file_names("a = 1\nb = 2\nprint(a)\nprint(")) == {"a": 1.0}
    # foo( and ( were never followed by a defined name: fall back to how often each is used.
    assert file_probabilities(file_names("a = 1\nb = 2\nfoo(")) == {"a": 0.5, "b": 0.5}


def test_file_probabilities_after_a_dot_use_attribute_names_only():
    probs = file_probabilities(file_names("self.x = 1\ny = 2\nself."))
    assert probs == {"x": 1.0}


def test_file_probabilities_filter_by_the_typed_letters():
    probs = file_probabilities(file_names("alpha = 1\nbeta = 2\nalpha\n"), partial="be")
    assert set(probs) == {"beta"}


# --- the model ---------------------------------------------------------------

def test_syntax_check_drops_a_word_that_cannot_go_there():
    # In training, every line after the first starts with "return" ...
    model = ASTModel.train(["def f():\n    x = 1\n    return x\n"])
    prefix = "y = 2\n"  # ... but at module level, return is a syntax error.
    assert model.variant(use_file_names=False, check_syntax=False).predict(prefix) == "return"
    assert model.variant(use_file_names=False, check_syntax=True).predict(prefix) == "x"


def test_file_names_win_when_the_ngram_is_unsure():
    # After "self." the training code had data once and items once.
    model = ASTModel.train(["class A:\n    def __init__(self, data, items):\n"
                            "        self.data = data\n        self.items = items\n"])
    prefix = "class B:\n    def __init__(self, path):\n        self.path = path\n        print(self."
    assert model.variant(use_file_names=False, check_syntax=False).predict(prefix) == "data"
    assert model.predict(prefix) == "path"
    assert model.suggest(prefix, k=3)[0] == "path"


def test_with_neither_part_the_model_is_the_word_ngram():
    model = ASTModel.train([CODE])
    plain = model.variant(use_file_names=False, check_syntax=False)
    for prefix in ["", "import ", "class K:\n    def __init__(self", "x = os."]:
        from models.tokenize_code import context_tokens
        assert plain.predict(prefix) == model.ngram.predict(context_tokens(prefix))


def test_suggestions_are_filtered_by_the_typed_letters():
    model = ASTModel.train([CODE])
    prefix = "total_count = 1\ntotal_sum = 2\nprint("
    assert model.suggest(prefix, k=5, partial="total_")[:2] == ["total_count", "total_sum"]


# --- validation and committed results ---------------------------------------

def test_validation_split_holds_out_training_files_only():
    train = [f"p/f{i}.py" for i in range(10)]
    fit, held_out = validation_split(train, share=0.2, seed=1)
    assert len(held_out) == 2 and not set(fit) & set(held_out)
    assert sorted(fit + held_out) == train


def test_local_weight_is_the_one_chosen_on_the_validation_set():
    rows = read_csv("ast_tuning.csv")
    assert len(rows) == 22
    for r in rows:
        r["local_weight"], r["accuracy"] = float(r["local_weight"]), float(r["accuracy"])
    assert best_weight(rows) == LOCAL_WEIGHT


def test_committed_ast_results():
    rows = {r["variant"]: r for r in read_csv("ast_results.csv")}
    assert set(rows) == set(AST_VARIANTS)
    ngram = next(r for r in read_csv("ngram_results.csv")
                 if r["model"] == "word" and r["n"] == "10" and r["backoff"] == "yes")
    # With neither part, the AST model must score exactly like the word 10-gram.
    assert rows["ngram_only"]["accuracy"] == ngram["accuracy"]
    assert float(rows["file_names+syntax_check"]["accuracy"]) > float(ngram["accuracy"])


def test_committed_ast_predictions_line_up_with_the_points():
    preds = read_csv("ast_predictions.csv")
    points = load_points()
    assert [p["target"] for p in preds] == [p.target for p in points]
    assert len(preds[0]) == 3 + len(AST_VARIANTS)
