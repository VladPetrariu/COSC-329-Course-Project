"""Read the train/test split produced by data/make_split.py.

Later steps (models, evaluation, editor) use these helpers instead of reading
the split files directly:

    from data.dataset import load_split, read_source
    for path in load_split("train"):
        code = read_source(path)
"""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"


def load_split(name):
    """Return the file paths (relative to data/raw/) in the "train" or "test" set."""
    if name not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', not {name!r}")
    lines = (SPLITS_DIR / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line]


def read_source(rel_path):
    """Return the text of one dataset file, with "\\n" line endings."""
    return (RAW_DIR / rel_path).read_text(encoding="utf-8")
