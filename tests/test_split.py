"""Tests for the dataset sources and the 70/30 train/test split (Step 1)."""

import ast
from pathlib import Path

import pytest

from data.dataset import RAW_DIR, load_split, read_source
from data.make_split import (
    MIN_LINES,
    check_file,
    collect_files,
    is_test_code,
    read_sources,
    split_files,
)

HAVE_RAW = RAW_DIR.is_dir() and any(RAW_DIR.iterdir())
needs_raw = pytest.mark.skipif(not HAVE_RAW, reason="run data/fetch_data.py first")


def project_of(rel_path):
    return rel_path.split("/", 1)[0]


# --- sources.csv -------------------------------------------------------------

def test_at_least_10_projects_with_full_source_info():
    sources = read_sources()
    assert len(sources) >= 10
    for s in sources:
        assert s["url"].startswith("https://github.com/"), s["name"]
        assert s["tag"] and s["license"] and s["source_dir"], s["name"]
        assert len(s["commit"]) == 40, s["name"]


# --- split logic (no download needed) ---------------------------------------

def test_split_is_deterministic_and_ignores_input_order():
    files = [f"p/f{i}.py" for i in range(20)]
    first = split_files(files, "p")
    again = split_files(list(reversed(files)), "p")
    assert first == again


def test_split_ratio_and_both_sets_nonempty():
    for n, expected_train in [(10, 7), (3, 2), (2, 1)]:
        files = [f"p/f{i}.py" for i in range(n)]
        train, test = split_files(files, "p")
        assert len(train) == expected_train
        assert len(test) == n - expected_train
        assert not set(train) & set(test)


def test_different_projects_get_different_shuffles():
    files = [f"f{i}.py" for i in range(20)]
    assert split_files(files, "a") != split_files(files, "b")


def test_is_test_code():
    assert is_test_code(Path("tests/test_core.py"))
    assert is_test_code(Path("sandbox/tests/util.py"))
    assert is_test_code(Path("conftest.py"))
    assert not is_test_code(Path("testing.py"))  # e.g. click/testing.py is library code
    assert not is_test_code(Path("core.py"))


def test_check_file_reasons(tmp_path):
    good = tmp_path / "good.py"
    good.write_text("\n".join(f"x{i} = {i}" for i in range(MIN_LINES)), encoding="utf-8")
    tiny = tmp_path / "tiny.py"
    tiny.write_text("from x import *\n", encoding="utf-8")
    broken = tmp_path / "broken.py"
    broken.write_text("\n".join(["def f(:"] * MIN_LINES), encoding="utf-8")
    latin1 = tmp_path / "latin1.py"
    latin1.write_bytes("s = 'caf\xe9'\n".encode("latin-1") * MIN_LINES)

    assert check_file(good) is None
    assert check_file(tiny).startswith("fewer than")
    assert check_file(broken) == "not valid Python 3"
    assert check_file(latin1) == "not UTF-8"


# --- the committed split files ----------------------------------------------

def test_committed_split_has_no_overlap_and_covers_every_project():
    train, test = load_split("train"), load_split("test")
    assert train and test
    assert not set(train) & set(test)
    names = {s["name"] for s in read_sources()}
    assert {project_of(p) for p in train} == names
    assert {project_of(p) for p in test} == names


def test_committed_split_is_about_70_30_by_file():
    train, test = load_split("train"), load_split("test")
    assert 0.65 <= len(train) / (len(train) + len(test)) <= 0.75


@needs_raw
def test_committed_split_matches_a_fresh_regeneration():
    train, test = [], []
    for source in read_sources():
        kept, _ = collect_files(source)
        tr, te = split_files(kept, source["name"])
        train += tr
        test += te
    assert sorted(train) == load_split("train")
    assert sorted(test) == load_split("test")


@needs_raw
def test_every_split_file_is_valid_python():
    for rel in load_split("train") + load_split("test"):
        ast.parse(read_source(rel))
