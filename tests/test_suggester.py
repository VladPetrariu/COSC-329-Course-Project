"""Tests for the editor's suggestion logic and session stats (Step 4)."""

import csv

from editor.suggester import SessionStats, Suggester, is_word_char, save_session_log
from models.ast_model import ASTModel
from models.ngram import MAX_N, LetterNGram, WordNGram
from models.tokenize_code import cursor_context

CODE = (
    "import os\n"
    "\n"
    "class Reader:\n"
    "    def __init__(self, path):\n"
    "        self.path = path\n"
    "        self.name = os.path.basename(path)\n"
    "\n"
    "    def read(self):\n"
    "        return open(self.path).read()\n"
)
WORD = Suggester("word", WordNGram.train([CODE], n=MAX_N, max_n=MAX_N))
LETTER = Suggester("letter", LetterNGram.train([CODE], n=MAX_N, max_n=MAX_N))
AST = Suggester("ast", ASTModel(WORD.model))


def test_suggestions_after_a_dot():
    partial, words = WORD.suggest("self.")
    assert partial == ""
    assert words[:2] == ["path", "name"]  # self.path twice, self.name once


def test_suggestions_are_filtered_by_the_partial_word():
    assert WORD.suggest("x = sel") == ("sel", ["self"])
    assert LETTER.suggest("x = self.pa") == ("pa", ["path"])


def test_ast_suggestions_include_names_defined_in_the_file():
    code = "def load(self, filename):\n    return open(file"
    assert WORD.suggest(code)[1] == []
    assert AST.suggest(code) == ("file", ["filename"])
    assert "return" not in AST.suggest("self.", force=True)[1]  # fails the syntax check


def test_a_word_typed_in_full_is_not_suggested_again():
    assert "self" not in WORD.suggest("x = self")[1]


def test_no_suggestions_between_words_unless_forced():
    assert WORD.suggest("x = ")[1] == []
    assert WORD.suggest("x = ", force=True)[1]


def test_no_suggestions_inside_comments_or_strings():
    assert WORD.suggest("# self.")[1] == []
    assert WORD.suggest("x = 'self.pa")[1] == []
    assert WORD.suggest('"""Docstring about self.')[1] == []


def test_cursor_context_knows_when_the_cursor_is_in_code():
    assert cursor_context("x = self.") == (["x", "=", "self", "."], True)
    assert cursor_context("x = 1  # note ")[1] is False
    assert cursor_context("x = 'abc ")[1] is False


def test_is_word_char():
    assert all(is_word_char(c) for c in "aZ_9")
    assert not any(is_word_char(c) for c in " .(:\n")


def test_session_stats():
    stats = SessionStats(typed_chars=20, typed_words=3)
    stats.record_accept("basename", "ba", rank=0)
    stats.record_accept("path", "", rank=2)
    assert (stats.accepted, stats.accepted_top) == (2, 1)
    assert stats.suggested_chars == 6 + 4
    assert stats.accept_rate == 2 / 5
    assert stats.suggested_share == 10 / 30
    assert stats.keystrokes_saved == 10 - 2
    assert "2 of 5 words (40%)" in stats.summary()


def test_session_log_has_one_row_per_model_used(tmp_path):
    used = SessionStats(typed_chars=5)
    used.record_accept("self", "s", rank=0)
    path = save_session_log({"Word 10-gram": used, "Letter 10-gram": SessionStats()}, tmp_path)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["model"] for r in rows] == ["Word 10-gram"]
    assert rows[0]["accepted"] == "1" and rows[0]["suggested_chars"] == "3"
    assert save_session_log({"unused": SessionStats()}, tmp_path) is None
