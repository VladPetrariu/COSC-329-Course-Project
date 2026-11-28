"""Tests for the letter and word n-gram models (Step 3).

The training code is tiny, so every expected count can be checked by hand.
"""

import pytest

from models.ngram import MAX_WORD_LENGTH, LetterNGram, NGramCounts, WordNGram

# Tokens: a = b <NEWLINE> a = c <NEWLINE> a = b <NEWLINE>
# Words (the outcomes counted): a, b, a, c, a, b  ->  a: 3, b: 2, c: 1, V = 3
CODE = "a = b\na = c\na = b\n"


# --- word model --------------------------------------------------------------

def test_word_model_picks_the_most_common_next_word():
    model = WordNGram.train([CODE], n=2)
    assert model.predict(["a", "="]) == "b"           # after "=": b twice, c once
    assert model.predict(["a", "=", "b", "<NEWLINE>"]) == "a"


def test_word_unigram_always_predicts_the_most_common_word():
    model = WordNGram.train([CODE], n=1)
    assert model.predict(["a", "="]) == "a"
    assert model.predict([]) == "a"


def test_word_model_pads_the_start_of_a_file():
    model = WordNGram.train(["import os\nx = 1\n"], n=3)
    assert model.predict([]) == "import"
    assert model.predict(["import"]) == "os"


def test_laplace_smoothing():
    model = WordNGram.train([CODE], n=2)
    # P(w | "=") = (count("=", w) + 1) / (count("=") + V) with count("=") = 3, V = 3
    assert model.probability(["a", "="], "b") == pytest.approx(3 / 6)
    assert model.probability(["a", "="], "c") == pytest.approx(2 / 6)
    assert model.probability(["a", "="], "zzz") == pytest.approx(1 / 6)  # unseen word


def test_unseen_context_without_backoff_gives_no_prediction():
    model = WordNGram.train([CODE], n=3, backoff=False)
    assert model.predict(["x", "="]) is None                       # ("x", "=") never seen
    assert model.probability(["x", "="], "b") == pytest.approx(1 / 3)  # uniform: 1 / V


def test_backoff_uses_the_longest_seen_context():
    model = WordNGram.train([CODE], n=3, backoff=True)
    assert model.predict(["x", "="]) == "b"   # falls back to ("=",)
    assert model.predict(["x", "+"]) == "a"   # falls back to the empty context


def test_ties_go_to_the_more_common_word_overall():
    # After "=": b once, c once (a tie). Overall, c is more common.
    model = WordNGram.train(["x = b\ny = c\nc\n"], n=2)
    assert model.predict(["x", "="]) == "c"


def test_suggestions_are_filtered_by_the_typed_letters():
    model = WordNGram.train(["self.name\nself.nested\nself.nested\nself.value\n"], n=3)
    assert model.suggest(["self", "."], k=3) == ["nested", "name", "value"]
    # A 4th and 5th slot are filled from shorter contexts (back-off): "self" is all that's left.
    assert model.suggest(["self", "."], k=5) == ["nested", "name", "value", "self"]
    assert model.suggest(["self", "."], k=5, partial="na") == ["name"]
    assert model.suggest(["self", "."], k=1) == ["nested"]


def test_backoff_fills_in_suggestions_from_shorter_contexts():
    model = WordNGram.train(["x = a\ny = b\nz = b\n"], n=3)
    # Context ("x", "=") was only followed by a; the shorter context ("=",) adds b.
    assert model.suggest(["x", "="], k=2) == ["a", "b"]
    assert model.variant(3, backoff=False).suggest(["x", "="], k=2) == ["a"]


def test_variants_share_counts_and_n_is_checked():
    model = WordNGram.train([CODE], n=2, max_n=4)
    small = model.variant(1, backoff=False)
    assert small.counts is model.counts
    assert small.predict(["a", "="]) == "a"
    with pytest.raises(ValueError):
        model.variant(5, backoff=True)


# --- letter model ------------------------------------------------------------

LETTER_CODE = "return x\nreturn y\nraise z\n"


def test_letter_model_spells_a_word_until_it_ends():
    model = LetterNGram.train([LETTER_CODE], n=3)
    assert model.predict("") == "return"            # start of a file
    # After "\nr": e once (return), a once (raise); e is more common overall.
    assert model.predict("return x\n") == "return"


def test_letter_model_continues_a_partial_word():
    model = LetterNGram.train([LETTER_CODE], n=3)
    assert model.suggest("return y\n", k=1, partial="ra") == ["raise"]
    assert model.suggest("return y\n", k=1, partial="ret") == ["return"]


def test_letter_model_first_character_starts_a_word():
    # After "= " the next character is always a digit, which cannot start a word.
    model = LetterNGram.train(["x = 1\ny = 2\n"], n=2, backoff=False)
    assert model.predict("z = ") is None
    backed_off = model.variant(2, backoff=True)
    assert backed_off.predict("z = ")[0].isidentifier()


def test_letter_model_word_length_is_capped():
    model = LetterNGram.train(["_" * 200 + "\n"], n=2)
    assert len(model.predict("")) == MAX_WORD_LENGTH


def test_letter_laplace_smoothing():
    model = LetterNGram.train(["ab ab ac\n"], n=2)
    # Characters: a b space c newline -> V = 5. After "a": b twice, c once.
    assert model.probability("a", "b") == pytest.approx((2 + 1) / (3 + 5))
    assert model.probability("a", "z") == pytest.approx(1 / (3 + 5))


# --- counts ------------------------------------------------------------------

def test_counts_tables_by_context_length():
    counts = NGramCounts([("\x02\x02abab", range(2, 6))], max_n=3)
    assert counts.following("") == {"a": 2, "b": 2}
    assert counts.following("a") == {"b": 2}
    assert counts.following("\x02\x02") == {"a": 1}
    assert counts.following("ba") == {"b": 1}
    assert counts.following("zz") is None
