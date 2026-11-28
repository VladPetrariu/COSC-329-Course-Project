"""Pick the fixed set of test questions that every model is scored on.

A prediction point is a place in a test file where a word (an identifier or a
keyword) starts. At each point a model sees only the code before it and has to
predict the whole word. Every model answers the same points, so their scores
can be compared directly.

The candidates are all word starts in the test files, found with
models/tokenize_code.py, so words inside strings, comments and f-strings are not
candidates. 2,000 of them are sampled uniformly with a fixed seed and saved to
evaluation/prediction_points.csv, which is committed.

Usage (from the repository root, after data/fetch_data.py):
    python -m evaluation.prediction_points
"""

import csv
import keyword
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from data.dataset import load_split, read_source
from models.tokenize_code import line_and_column, tokenize_code

EVAL_DIR = Path(__file__).resolve().parent
POINTS_CSV = EVAL_DIR / "prediction_points.csv"
SEED = 329
N_POINTS = 2000
FIELDS = ["id", "file", "offset", "line", "col", "target", "is_keyword"]


@dataclass(frozen=True)
class PredictionPoint:
    id: int
    file: str          # path relative to data/raw/
    offset: int        # character offset in the file where the target word starts
    line: int          # 1-based line number, for reading the CSV by eye
    col: int           # 0-based column
    target: str        # the word the model should predict
    is_keyword: bool   # True for Python keywords such as return or def


def candidate_points(rel_paths):
    """Return (file, offset, word) for every word start in the given files."""
    candidates = []
    for rel in rel_paths:
        for tok in tokenize_code(read_source(rel)):
            if tok.is_word:
                candidates.append((rel, tok.offset, tok.text))
    return candidates


def sample_points(candidates, n=N_POINTS, seed=SEED):
    """Pick n candidates with a fixed seed, kept in their original order."""
    if n > len(candidates):
        raise ValueError(f"asked for {n} points but there are only {len(candidates)}")
    chosen = random.Random(seed).sample(range(len(candidates)), n)
    return [candidates[i] for i in sorted(chosen)]


def build_points(candidates, n=N_POINTS, seed=SEED):
    """Sample n candidates and turn them into numbered PredictionPoints."""
    points, texts = [], {}
    for i, (rel, offset, word) in enumerate(sample_points(candidates, n, seed)):
        if rel not in texts:
            texts[rel] = read_source(rel)
        line, col = line_and_column(texts[rel], offset)
        points.append(PredictionPoint(i, rel, offset, line, col, word, keyword.iskeyword(word)))
    return points


def save_points(points, path=POINTS_CSV):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for p in points:
            writer.writerow([p.id, p.file, p.offset, p.line, p.col, p.target, int(p.is_keyword)])


def load_points(path=POINTS_CSV):
    """Return the committed prediction points, in file order."""
    with open(path, newline="", encoding="utf-8") as f:
        return [
            PredictionPoint(
                id=int(row["id"]),
                file=row["file"],
                offset=int(row["offset"]),
                line=int(row["line"]),
                col=int(row["col"]),
                target=row["target"],
                is_keyword=row["is_keyword"] == "1",
            )
            for row in csv.DictReader(f)
        ]


def main():
    test_files = load_split("test")
    candidates = candidate_points(test_files)
    points = build_points(candidates)
    save_points(points)

    by_project = Counter(p.file.split("/", 1)[0] for p in points)
    n_keywords = sum(p.is_keyword for p in points)
    print(f"{len(candidates):,} word starts in {len(test_files)} test files; "
          f"sampled {len(points):,} (seed {SEED}).")
    print(f"Keywords: {n_keywords} ({n_keywords / len(points):.0%}), "
          f"identifiers: {len(points) - n_keywords}.\n")
    print(f"{'project':<16}{'points':>7}")
    for project, count in sorted(by_project.items()):
        print(f"{project:<16}{count:>7}")
    print(f"\nSaved {POINTS_CSV.relative_to(EVAL_DIR.parent).as_posix()}")


if __name__ == "__main__":
    main()
