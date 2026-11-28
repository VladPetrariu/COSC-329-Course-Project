"""Build the 70% train / 30% test split from the downloaded projects.

For each project in data/sources.csv this script:
  1. collects the .py files in its source folder, skipping test code;
  2. drops files that are tiny (under 10 non-blank lines), not UTF-8, too large,
     or not valid Python;
  3. shuffles the remaining files with a fixed seed and puts 70% in train.

The split is done by file within each project, so every project contributes to
both sets. Each project gets its own seeded shuffle, so adding or removing one
project never changes how the others are split.

Outputs (in data/splits/, committed to the repo):
  train.txt, test.txt   one file path per line, relative to data/raw/
  summary.csv           files, lines and characters per project and set
  excluded.csv          every skipped file and why

Usage (from the repository root, after data/fetch_data.py):
    python data/make_split.py
"""

import ast
import csv
import random
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
SOURCES_CSV = DATA_DIR / "sources.csv"

SEED = 329
TRAIN_RATIO = 0.7
MAX_BYTES = 250_000  # guard against generated or data-heavy files
MIN_LINES = 10  # skip re-export stubs such as "from attr.converters import *"
TEST_DIR_NAMES = {"tests", "test", "testing"}


def read_sources(path=SOURCES_CSV):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_test_code(rel_path):
    name = rel_path.name
    return (
        any(part in TEST_DIR_NAMES for part in rel_path.parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def check_file(path):
    """Return None if the file is usable, otherwise the reason to skip it."""
    data = path.read_bytes()
    if len(data) > MAX_BYTES:
        return "too large"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return "not UTF-8"
    if sum(1 for line in text.splitlines() if line.strip()) < MIN_LINES:
        return f"fewer than {MIN_LINES} non-blank lines"
    try:
        ast.parse(text)
    except SyntaxError:
        return "not valid Python 3"
    return None


def collect_files(source, raw_dir=RAW_DIR):
    """Return (kept, excluded) for one project.

    kept is a sorted list of paths relative to raw_dir (as POSIX strings);
    excluded is a list of (path, reason) pairs.
    """
    project_dir = raw_dir / source["name"]
    source_dir = project_dir / source["source_dir"]
    if not source_dir.is_dir():
        sys.exit(f"Missing {source_dir}. Run data/fetch_data.py first.")

    kept, excluded = [], []
    for path in sorted(source_dir.rglob("*.py")):
        rel = path.relative_to(raw_dir)
        if is_test_code(path.relative_to(source_dir)):
            excluded.append((rel.as_posix(), "test code"))
            continue
        reason = check_file(path)
        if reason:
            excluded.append((rel.as_posix(), reason))
        else:
            kept.append(rel.as_posix())
    return kept, excluded


def split_files(files, project_name, seed=SEED, train_ratio=TRAIN_RATIO):
    """Deterministically split one project's files into (train, test)."""
    files = sorted(files)
    rng = random.Random(f"{seed}:{project_name}")
    rng.shuffle(files)
    n_train = round(len(files) * train_ratio)
    if len(files) >= 2:
        n_train = min(max(n_train, 1), len(files) - 1)  # at least 1 in each set
    return sorted(files[:n_train]), sorted(files[n_train:])


def text_stats(rel_paths, raw_dir=RAW_DIR):
    lines = chars = 0
    for rel in rel_paths:
        text = (raw_dir / rel).read_text(encoding="utf-8")
        lines += text.count("\n")
        chars += len(text)
    return lines, chars


def write_lines(path, items):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{item}\n" for item in items)


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    SPLITS_DIR.mkdir(exist_ok=True)
    all_train, all_test, all_excluded, summary = [], [], [], []

    for source in read_sources():
        kept, excluded = collect_files(source)
        train, test = split_files(kept, source["name"])
        train_lines, train_chars = text_stats(train)
        test_lines, test_chars = text_stats(test)
        summary.append([
            source["name"], source["license"], len(train), len(test),
            train_lines, test_lines, train_chars, test_chars,
        ])
        all_train += train
        all_test += test
        all_excluded += excluded

    totals = [sum(row[i] for row in summary) for i in range(2, 8)]
    summary.append(["TOTAL", "", *totals])

    write_lines(SPLITS_DIR / "train.txt", sorted(all_train))
    write_lines(SPLITS_DIR / "test.txt", sorted(all_test))
    write_csv(
        SPLITS_DIR / "summary.csv",
        ["project", "license", "train_files", "test_files",
         "train_lines", "test_lines", "train_chars", "test_chars"],
        summary,
    )
    write_csv(SPLITS_DIR / "excluded.csv", ["path", "reason"], sorted(all_excluded))

    print(f"{'project':<16}{'train':>7}{'test':>6}{'train lines':>13}{'test lines':>12}")
    for row in summary:
        print(f"{row[0]:<16}{row[2]:>7}{row[3]:>6}{row[4]:>13}{row[5]:>12}")
    print(f"\nExcluded {len(all_excluded)} files (see data/splits/excluded.csv).")


if __name__ == "__main__":
    main()
