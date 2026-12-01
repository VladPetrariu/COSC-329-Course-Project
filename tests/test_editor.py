"""Tests for the Tkinter editor (Step 4).

The window is created but kept hidden, and typing is simulated with
EditorApp.type_text(), so the tests need a display but no keyboard.
"""

import tkinter as tk

import pytest

from editor.editor import INDENT, EditorApp
from editor.suggester import CHOICES
from models.ngram import MAX_N, LetterNGram, WordNGram
from tests.test_suggester import CODE

MODELS = {
    "word": WordNGram.train([CODE], n=MAX_N, max_n=MAX_N),
    "letter": LetterNGram.train([CODE], n=MAX_N, max_n=MAX_N),
}
WORD_10 = next(c for c in CHOICES if c.kind == "word" and c.n == 10)
AST = next(c for c in CHOICES if c.kind == "ast")


@pytest.fixture(scope="module")
def tk_root():
    # One Tk for all the tests: on Windows, creating and destroying many Tk
    # instances in one process sometimes fails with "Can't find a usable tk.tcl".
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tk could not start: {error}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def app(tk_root, tmp_path):
    window = tk.Toplevel(tk_root)
    window.withdraw()
    editor = EditorApp(window, choice=WORD_10, base_models=MODELS, log_dir=tmp_path)
    yield editor
    try:
        window.destroy()
    except tk.TclError:
        pass  # already closed by the test


def content(app):
    return app.text.get("1.0", "end-1c")


def test_typing_a_partial_word_shows_suggestions_and_accepting_completes_it(app):
    app.type_text("x = sel")
    assert app.suggestions == ["self"]
    app.accept()
    assert content(app) == "x = self"
    assert app.suggestions == []
    stats = app.current_stats
    assert (stats.accepted, stats.suggested_chars, stats.typed_chars) == (1, 1, 7)


def test_suggestions_after_a_dot_and_choosing_with_the_arrow_keys(app):
    app.type_text("self.")
    assert app.suggestions[:2] == ["path", "name"]
    assert app._move_selection(1) == "break"
    app.accept()
    assert content(app) == "self.name"
    assert app.current_stats.accepted_top == 0


def test_tab_accepts_or_indents(app):
    assert app._on_tab() == "break"
    assert content(app) == INDENT
    app.type_text("return sel")
    app._on_tab()
    assert content(app) == INDENT + "return self"


def test_enter_keeps_and_deepens_indentation(app):
    app.type_text("def f():")
    app._on_return()
    app.type_text("x = 1")
    app._on_return()
    assert content(app) == "def f():\n" + INDENT + "x = 1\n" + INDENT


def test_escape_closes_the_suggestions(app):
    app.type_text("self.")
    assert app.suggestions
    assert app._on_escape() == "break"
    assert app.suggestions == []
    assert app._on_escape() is None  # nothing to close: Esc does its usual thing


def test_no_suggestions_while_writing_a_comment(app):
    app.type_text("# self.")
    assert app.suggestions == []


def test_words_typed_by_hand_and_accepted_words_are_counted_separately(app):
    app.type_text("import os\nx = sel")   # import, os and x are typed by hand
    app.accept()                         # self comes from a suggestion
    app.type_text("\n")
    stats = app.current_stats
    assert (stats.typed_words, stats.accepted) == (3, 1)
    assert stats.accept_rate == 1 / 4


def test_switching_models_keeps_separate_stats(app):
    app.type_text("x = sel")
    app.accept()
    letter = next(c for c in CHOICES if c.kind == "letter")
    app.select_model(letter)
    assert app.suggester.kind == "letter"
    assert app.current_stats.accepted == 0
    app.type_text(" = self.pa")
    assert app.suggestions == ["path"]
    assert app.stats[WORD_10.label].accepted == 1


def test_the_ast_model_is_the_default_and_suggests_names_from_the_file(app):
    assert CHOICES[0] is AST
    app.type_text("def load(self, filename):\n    return open(file")
    assert app.suggestions == []            # the word n-gram never saw a word like "file..."
    app.select_model(AST)                   # built on the trained word n-gram: no training
    assert app.suggester.kind == "ast"
    app.refresh_suggestions()
    assert app.suggestions == ["filename"]  # the parameter defined on the line above


def test_closing_saves_the_session_stats(app, tmp_path):
    app.type_text("x = sel")
    app.accept()
    app.text.edit_modified(False)  # nothing to save, so no dialog
    app.close()
    assert len(list(tmp_path.glob("session_*.csv"))) == 1


def test_open_and_save_a_file(app, tmp_path):
    source = tmp_path / "example.py"
    source.write_text("print('hi')\n", encoding="utf-8")
    app.open_file(source)
    assert content(app) == "print('hi')\n"
    app.text.insert("end", "x = 1\n")
    app.save()
    assert source.read_text(encoding="utf-8") == "print('hi')\nx = 1\n"
