"""Tests for the fixed prediction points (Step 2)."""

import pytest

from data.dataset import RAW_DIR, load_split, read_source
from evaluation.prediction_points import (
    N_POINTS,
    build_points,
    candidate_points,
    load_points,
    sample_points,
)

HAVE_RAW = RAW_DIR.is_dir() and any(RAW_DIR.iterdir())
needs_raw = pytest.mark.skipif(not HAVE_RAW, reason="run data/fetch_data.py first")


def test_sampling_is_deterministic_and_keeps_order():
    candidates = [("f.py", i, f"w{i}") for i in range(100)]
    first = sample_points(candidates, n=10, seed=1)
    assert first == sample_points(candidates, n=10, seed=1)
    assert first != sample_points(candidates, n=10, seed=2)
    assert first == sorted(first, key=lambda c: c[1])
    assert len(set(first)) == 10


def test_sampling_more_than_available_fails():
    with pytest.raises(ValueError):
        sample_points([("f.py", 0, "x")], n=2)


def test_committed_points_are_well_formed():
    points = load_points()
    assert len(points) == N_POINTS
    assert [p.id for p in points] == list(range(N_POINTS))
    assert len({(p.file, p.offset) for p in points}) == N_POINTS
    test_files = set(load_split("test"))
    for p in points:
        assert p.file in test_files
        assert p.target.isidentifier()


def test_committed_points_cover_every_project():
    projects = {p.file.split("/", 1)[0] for p in load_points()}
    assert projects == {rel.split("/", 1)[0] for rel in load_split("test")}


@needs_raw
def test_each_point_is_the_start_of_its_target_word():
    texts = {}
    for p in load_points():
        if p.file not in texts:
            texts[p.file] = read_source(p.file)
        text = texts[p.file]
        assert text[p.offset:p.offset + len(p.target)] == p.target
        before = text[p.offset - 1] if p.offset else " "
        assert not (before.isalnum() or before == "_"), p
        line_text = text.split("\n")[p.line - 1]  # not splitlines(): it also splits on \f
        assert line_text[p.col:p.col + len(p.target)] == p.target


@needs_raw
def test_committed_points_match_a_fresh_regeneration():
    assert build_points(candidate_points(load_split("test"))) == load_points()
