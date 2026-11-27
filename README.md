# Mini-Copilot

COSC 329 Learning Analytics – Term Project (Option 1: Mini-Copilot)

Vlad Petrariu (solo)

## Overview

A small code-completion tool for Python that predicts the next word while the user types. The project compares letter n-gram, word n-gram, and AST-based models on a dataset of open-source Python projects, then puts the best model into a basic text editor to test the coding experience.

## Plan

- Collect 10+ open-source Python projects as the dataset and split them 70% training / 30% testing
- Train letter n-gram and word n-gram models for n = 1 to 10, using Laplace smoothing for unseen tokens
- Build an AST-based model using an error-tolerant parser (parso) to handle incomplete code
- Evaluate every model with two metrics: accuracy (exact match) and normalized edit distance (Levenshtein)
- Add the best model to a simple text editor (Tkinter), then swap in a second model and compare the experience

See [PLAN.md](PLAN.md) for the step-by-step plan, design decisions, and deadlines.

## Repository Structure

```
data/        dataset sources and train/test splits
models/      n-gram and AST models
evaluation/  prediction experiment and metrics
editor/      text editor with word suggestions
report/      results and final report
```

## Dataset Sources

The dataset is the library source code of 11 open-source Python projects, each pinned to a
release tag and commit (see [data/sources.csv](data/sources.csv)). Only the main package
folder is used; test code, tiny re-export stubs (under 10 non-blank lines), and files that
are not valid Python 3 are skipped (see [data/splits/excluded.csv](data/splits/excluded.csv)).

| Project | Source | Version | License | Train files | Test files | Train lines | Test lines |
|---|---|---|---|---:|---:|---:|---:|
| requests | [psf/requests](https://github.com/psf/requests) | v2.34.2 | Apache-2.0 | 13 | 6 | 4,982 | 1,403 |
| flask | [pallets/flask](https://github.com/pallets/flask) | 3.1.3 | BSD-3-Clause | 16 | 7 | 6,041 | 3,155 |
| click | [pallets/click](https://github.com/pallets/click) | 8.5.1 | BSD-3-Clause | 12 | 5 | 10,338 | 2,368 |
| jinja | [pallets/jinja](https://github.com/pallets/jinja) | 3.1.6 | BSD-3-Clause | 17 | 7 | 10,356 | 4,063 |
| itsdangerous | [pallets/itsdangerous](https://github.com/pallets/itsdangerous) | 2.2.0 | BSD-3-Clause | 6 | 2 | 888 | 311 |
| attrs | [python-attrs/attrs](https://github.com/python-attrs/attrs) | 26.1.0 | MIT | 10 | 4 | 2,541 | 3,749 |
| more-itertools | [more-itertools/more-itertools](https://github.com/more-itertools/more-itertools) | v11.2.1 | MIT | 1 | 1 | 1,617 | 5,644 |
| toolz | [pytoolz/toolz](https://github.com/pytoolz/toolz) | 1.2.0 | BSD-3-Clause | 8 | 4 | 2,470 | 1,324 |
| sqlparse | [andialbrecht/sqlparse](https://github.com/andialbrecht/sqlparse) | 0.6.1 | BSD-3-Clause | 14 | 6 | 3,771 | 615 |
| markdown | [Python-Markdown/markdown](https://github.com/Python-Markdown/markdown) | 3.11.4 | BSD-3-Clause | 22 | 10 | 5,471 | 3,480 |
| boltons | [mahmoud/boltons](https://github.com/mahmoud/boltons) | 26.2.0 | BSD-3-Clause | 20 | 9 | 11,771 | 5,618 |
| **Total** | | | | **139** | **61** | **60,246** | **31,730** |

**Split:** within each project, files are shuffled with a fixed seed (329) and 70% of them go
to training, 30% to testing. Whole files stay in one set, so no code is shared between
train and test. By file count the split is 70/30 (139/61). By lines it is 66/34, because
file sizes vary (for example, more-itertools' largest file, `more.py`, landed in test).
The exact file lists are in [data/splits/train.txt](data/splits/train.txt) and
[data/splits/test.txt](data/splits/test.txt).

## Setup

Requires Python 3.10 or newer (developed on 3.14). From the repository root:

```
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Download the dataset (about 27 MB, needs `git`) and rebuild the split:

```
python data/fetch_data.py
python data/make_split.py
```

`fetch_data.py` checks every download against the pinned commit in `data/sources.csv`.
`make_split.py` regenerates the same split files that are committed in `data/splits/`.

Run the tests:

```
pytest
```

## Status

In progress. Step 0 (environment setup) and Step 1 (dataset and split) are done.
Next: Step 2, tokenizer, prediction points, and metrics.
