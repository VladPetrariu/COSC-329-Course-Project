"""Tests for the code tokenizer (Step 2)."""

import pytest

from data.dataset import RAW_DIR, read_source
from evaluation.prediction_points import load_points
from models.tokenize_code import (
    context_tokens,
    line_and_column,
    split_partial_word,
    tokenize_code,
)

HAVE_RAW = RAW_DIR.is_dir() and any(RAW_DIR.iterdir())
needs_raw = pytest.mark.skipif(not HAVE_RAW, reason="run data/fetch_data.py first")


def texts(code):
    return [t.text for t in tokenize_code(code)]


# --- complete code -----------------------------------------------------------

def test_names_and_operators_kept_strings_numbers_replaced_comments_dropped():
    code = 'x = os.path.join(a, "s", 1)  # a comment\n'
    assert texts(code) == [
        "x", "=", "os", ".", "path", ".", "join", "(", "a", ",", "<STR>", ",", "<NUM>", ")",
        "<NEWLINE>",
    ]


def test_indentation_and_blank_lines():
    code = "def f():\n\n    return 1\n"
    assert texts(code) == [
        "def", "f", "(", ")", ":", "<NEWLINE>",
        "<INDENT>", "return", "<NUM>", "<NEWLINE>", "<DEDENT>",
    ]


def test_fstring_is_a_single_string_token():
    assert texts('y = f"{a}-{b!r}" + z\n') == ["y", "=", "<STR>", "+", "z", "<NEWLINE>"]


def test_only_names_are_words_and_offsets_point_at_them():
    code = "if x:\n    return self.name\n"
    tokens = tokenize_code(code)
    words = [t for t in tokens if t.is_word]
    assert [t.text for t in words] == ["if", "x", "return", "self", "name"]
    for t in words:
        assert code[t.offset:t.offset + len(t.text)] == t.text


def test_offsets_count_characters_not_bytes():
    code = "é = 1; ab = é\n"
    last = [t for t in tokenize_code(code) if t.is_word][-1]
    assert last.offset == 12 and code[last.offset] == "é"


# --- cut-off code ------------------------------------------------------------

def test_context_inside_open_brackets():
    assert context_tokens("def foo(") == ["def", "foo", "("]
    assert context_tokens("x = f(a,\n      ") == ["x", "=", "f", "(", "a", ","]


def test_context_on_a_fresh_indented_line():
    assert context_tokens("def f():\n    ")[-2:] == ["<NEWLINE>", "<INDENT>"]


def test_context_after_leaving_a_block():
    assert context_tokens("def f():\n    x = 1\n")[-2:] == ["<NEWLINE>", "<DEDENT>"]


def test_context_ending_in_a_number_or_whole_word():
    assert context_tokens("x = 12") == ["x", "=", "<NUM>"]
    assert context_tokens("import os") == ["import", "os"]


def test_context_inside_a_string_or_comment_does_not_crash():
    assert context_tokens("x = 'abc") == ["x", "="]
    assert context_tokens('"""doc\nstring') == []
    assert context_tokens("x = 1  # note") == ["x", "=", "<NUM>"]


def test_split_partial_word():
    assert split_partial_word("x = os.pa") == ("x = os.", "pa")
    assert split_partial_word("x = os.") == ("x = os.", "")
    assert split_partial_word("    ret") == ("    ", "ret")
    assert split_partial_word("y = 0xff") == ("y = 0xff", "")  # a number, not a word


def test_line_and_column():
    code = "ab\ncd\n"
    assert line_and_column(code, 0) == (1, 0)
    assert line_and_column(code, 4) == (2, 1)


def test_context_matches_full_tokenization_at_every_word():
    code = (
        "import os\n"
        "\n"
        "class A(Base):\n"
        "    '''Docstring.'''\n"
        "    def run(self, path=None):\n"
        "        # comment\n"
        "        if path:\n"
        "            return os.path.join(\n"
        "                path, f'{self.name}.py')\n"
        "        return None\n"
        "\n"
        "print(A().run())\n"
    )
    tokens = tokenize_code(code)
    for i, tok in enumerate(tokens):
        if tok.is_word:
            assert context_tokens(code[:tok.offset]) == [t.text for t in tokens[:i]], tok


@needs_raw
def test_context_matches_full_tokenization_at_prediction_points():
    """The editor and the evaluation see exactly the context the model trained on."""
    cache = {}
    for point in load_points()[::10]:  # every 10th point keeps the test fast
        if point.file not in cache:
            text = read_source(point.file)
            cache[point.file] = (text, tokenize_code(text))
        text, tokens = cache[point.file]
        i = next(k for k, t in enumerate(tokens) if t.offset == point.offset and t.is_word)
        assert context_tokens(text[:point.offset]) == [t.text for t in tokens[:i]], point
