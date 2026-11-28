"""Tests for the evaluation metrics (Step 2)."""

import pytest

from evaluation.metrics import levenshtein, normalized_edit_distance, summarize


def test_levenshtein_known_values():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "") == 3
    assert levenshtein("self", "self") == 0
    assert levenshtein("flaw", "lawn") == 2


def test_levenshtein_is_symmetric():
    assert levenshtein("range", "return") == levenshtein("return", "range")


def test_normalized_edit_distance():
    assert normalized_edit_distance("number", "numbers") == pytest.approx(1 / 7)
    assert normalized_edit_distance("self", "self") == 0.0
    assert normalized_edit_distance("abc", "xyz") == 1.0
    assert normalized_edit_distance("", "") == 0.0


def test_no_prediction_scores_as_completely_wrong():
    assert normalized_edit_distance(None, "return") == 1.0
    assert normalized_edit_distance("", "return") == 1.0


def test_normalized_edit_distance_stays_between_0_and_1():
    words = ["", "a", "self", "return", "range", "isinstance", "x1"]
    for a in words:
        for b in words:
            assert 0.0 <= normalized_edit_distance(a, b) <= 1.0


def test_summarize():
    scores = summarize(["self", "rang", None], ["self", "range", "return"])
    assert scores["n"] == 3
    assert scores["accuracy"] == pytest.approx(1 / 3)
    assert scores["edit_distance"] == pytest.approx((0 + 1 + 6) / 3)
    assert scores["normalized_edit_distance"] == pytest.approx((0 + 1 / 5 + 1) / 3)


def test_summarize_rejects_bad_input():
    with pytest.raises(ValueError):
        summarize(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        summarize([], [])
