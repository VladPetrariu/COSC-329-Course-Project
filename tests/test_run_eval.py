"""Tests for the n-gram evaluation runner and its committed results (Step 3)."""

import csv

import pytest

from data.dataset import RAW_DIR, load_split, read_source
from evaluation.prediction_points import PredictionPoint, load_points
from evaluation.run_eval import RESULTS_DIR, evaluate, point_contexts
from models.ngram import MAX_N, LetterNGram, WordNGram
from models.tokenize_code import context_tokens

HAVE_RAW = RAW_DIR.is_dir() and any(RAW_DIR.iterdir())
needs_raw = pytest.mark.skipif(not HAVE_RAW, reason="run data/fetch_data.py first")


def read_csv(name):
    with open(RESULTS_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_evaluate_scores_every_variant():
    code = "a = b\na = c\na = b\n"
    trained = {
        "word": WordNGram.train([code], n=MAX_N, max_n=MAX_N),
        "letter": LetterNGram.train([code], n=MAX_N, max_n=MAX_N),
    }
    points = [PredictionPoint(0, "f.py", 4, 1, 4, "b", False)]
    contexts = {"word": {0: ["a", "="]}, "letter": {0: "a = "}}
    rows, predictions = evaluate(trained, points, contexts)
    assert len(rows) == len(predictions) == 2 * MAX_N * 2
    word_n2 = next(r for r in rows if r["model"] == "word" and r["n"] == 2 and r["backoff"] == "yes")
    assert word_n2["accuracy"] == 1.0 and word_n2["coverage"] == 1.0
    assert predictions["word_n2_backoff"] == ["b"]


def test_committed_results_cover_all_40_models():
    rows = read_csv("ngram_results.csv")
    keys = {(r["model"], int(r["n"]), r["backoff"]) for r in rows}
    assert keys == {(m, n, b) for m in ("word", "letter") for n in range(1, 11) for b in ("no", "yes")}
    for r in rows:
        assert 0 <= float(r["accuracy"]) <= 1
        assert 0 <= float(r["normalized_edit_distance"]) <= 1
        assert int(r["points"]) == len(load_points())
        if r["backoff"] == "yes":
            assert float(r["coverage"]) == 1.0  # back-off always reaches a seen context


def test_backoff_makes_no_difference_for_unigrams():
    rows = {(r["model"], r["n"], r["backoff"]): r for r in read_csv("ngram_results.csv")}
    for model in ("word", "letter"):
        assert rows[(model, "1", "no")]["accuracy"] == rows[(model, "1", "yes")]["accuracy"]


def test_committed_predictions_line_up_with_the_points():
    preds = read_csv("ngram_predictions.csv")
    points = load_points()
    assert [int(p["id"]) for p in preds] == [p.id for p in points]
    assert [p["target"] for p in preds] == [p.target for p in points]
    assert len(preds[0]) == 3 + 40


@needs_raw
def test_point_contexts_match_what_the_editor_would_see():
    points = load_points()[::50]
    contexts = point_contexts(points)
    for p in points:
        prefix = read_source(p.file)[:p.offset]
        assert contexts["word"][p.id] == context_tokens(prefix)[-(MAX_N - 1):]
        assert contexts["letter"][p.id] == prefix[-(MAX_N - 1):]


@needs_raw
def test_word_results_match_a_fresh_run():
    """Retrains the word model (about 1 s) and checks its 20 committed rows."""
    points = load_points()
    trained = {"word": WordNGram.train(
        [read_source(r) for r in load_split("train")], n=MAX_N, max_n=MAX_N)}
    rows, _ = evaluate(trained, points, point_contexts(points))
    committed = [r for r in read_csv("ngram_results.csv") if r["model"] == "word"]
    assert [{k: str(v) for k, v in r.items()} for r in rows] == committed
