"""Smoke tests: the environment has what the project needs."""

import sys

import parso


def test_python_version():
    assert sys.version_info >= (3, 10)


def test_parso_parses_incomplete_code():
    # The AST model depends on parso accepting code that stops mid-statement.
    grammar = parso.load_grammar()
    module = grammar.parse("import os\nx = os.")
    last = module.get_last_leaf().get_previous_leaf()
    assert last.value == "."


def test_parso_flags_bad_next_word():
    # After "os." a name is valid syntax; a keyword such as "class" is not.
    grammar = parso.load_grammar()
    good = list(grammar.iter_errors(grammar.parse("import os\nx = os.path")))
    bad = list(grammar.iter_errors(grammar.parse("import os\nx = os.class")))
    assert good == []
    assert bad and bad[0].start_pos == (2, 7)


def test_tkinter_available():
    import tkinter  # noqa: F401
