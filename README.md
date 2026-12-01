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

## Evaluation Setup

**Task.** At the start of a word, predict the whole word from the code before it. A word is
a Python identifier or keyword (`self`, `range`, `return`, ...).

**Tokens.** The word n-gram model reads code as tokens from Python's `tokenize` module
([models/tokenize_code.py](models/tokenize_code.py)). Identifiers, keywords and operators are
kept as they are, strings and numbers become `<STR>` and `<NUM>`, line ends and indentation
become `<NEWLINE>`, `<INDENT>` and `<DEDENT>`, and comments are dropped. Cut-off code (what
the editor and the tests give a model) produces exactly the same tokens as the full file
would up to that point. The letter n-gram model reads the raw characters instead.

**Prediction points.** All 54,250 word starts in the 61 test files are candidates, not
counting words inside strings and comments. 2,000 of them are sampled with a fixed seed
(329) and saved in [evaluation/prediction_points.csv](evaluation/prediction_points.csv)
(file, character offset, line, column, target word). Every model is scored on these same
2,000 points. 25% of the targets are keywords and 75% are identifiers.

**Metrics** ([evaluation/metrics.py](evaluation/metrics.py)):

- *Accuracy*: the share of predictions that exactly match the target word.
- *Normalized edit distance*: the Levenshtein distance divided by the length of the longer
  word, from 0 (perfect) to 1 (nothing in common). A near miss like `number` for `numbers`
  scores 1/7. A missing prediction scores 1.

## N-gram Models

Both models ([models/ngram.py](models/ngram.py)) are trained on the training files only.
They count how often each symbol follows each context of n−1 symbols and predict the most
common one:

- **Word n-gram:** the symbols are tokens, and it predicts the next word from the previous
  n−1 tokens.
- **Letter n-gram:** the symbols are characters, and it spells the next word one letter at a
  time from the previous n−1 characters. The first letter must be one that can start a
  word, and it stops when the next character would end the word.

**Laplace smoothing:** P(s | context) = (count(context, s) + 1) / (count(context) + V), where
V is the number of distinct symbols. Unseen words get a small non-zero probability. An
unseen context gives every word the same probability, 1/V, which leaves the model with
nothing to choose. So each n is run two ways:

- **plain:** no prediction for an unseen context (scored as wrong).
- **back-off:** the context is shortened by dropping its oldest symbol until a seen one is
  found.

Ties go to the symbol that is more common overall. Each file is padded with start symbols,
so the first words of a file also have a full context.

### Results (2,000 test points)

Accuracy (higher is better) and normalized edit distance (NED, lower is better), from
[evaluation/results/ngram_results.csv](evaluation/results/ngram_results.csv):

| n | Word, plain | Word, back-off | Letter, plain | Letter, back-off |
|---:|---|---|---|---|
| 1 | 8.1% / 0.821 | 8.1% / 0.821 | 0.2% / 0.891 | 0.2% / 0.891 |
| 2 | 15.2% / 0.758 | 15.2% / 0.758 | 0.0% / 0.872 | 0.0% / 0.872 |
| 3 | 21.2% / 0.707 | 22.9% / 0.676 | 9.2% / 0.804 | 9.2% / 0.804 |
| 4 | 20.8% / 0.722 | 24.6% / 0.660 | 12.4% / 0.758 | 12.4% / 0.757 |
| 5 | 19.6% / 0.756 | 27.1% / 0.640 | 15.2% / 0.737 | 15.7% / 0.730 |
| 6 | 16.9% / 0.795 | 27.8% / 0.633 | 18.6% / 0.710 | 19.4% / 0.696 |
| 7 | 14.3% / 0.831 | 28.4% / 0.626 | 20.5% / 0.701 | 21.8% / 0.678 |
| 8 | 11.7% / 0.865 | 28.4% / 0.625 | 20.2% / 0.707 | 22.2% / 0.671 |
| 9 | 9.8% / 0.889 | 28.5% / 0.625 | 21.4% / 0.703 | 24.0% / 0.657 |
| 10 | 8.2% / 0.910 | **28.8% / 0.623** | 21.3% / 0.711 | 24.9% / 0.649 |

Observations so far:

- **Back-off matters more as n grows.** Without it, longer contexts are mostly unseen: the
  plain word 10-gram makes a prediction at only 13% of points, so its accuracy falls after
  n = 3. With back-off the word model keeps improving up to n = 10, though gains are small
  after n = 7.
- **The word model beats the letter model at every n.** Letter models need long contexts
  to work at all. The letter 2-gram never gets a word right: after `self.` its most likely
  letter is `_`, and after `_` it is `_` again, so it spells `____…` until the 50-character
  cap.
- **Keywords are much easier than identifiers.** The best model (word 10-gram, back-off) gets
  46% of keywords right but only 23% of identifiers.
- **The baselines are what you'd expect.** The word 1-gram always predicts `self`, the most
  common word (8% of the points), and the letter 1-gram always predicts `e`.

## AST Model

The AST model ([models/ast_model.py](models/ast_model.py)) uses the code's syntax tree. The
code before the prediction point is parsed with **parso**, an error-tolerant Python parser.
parso builds a tree even when the code is cut off mid-statement, by filling the gap with
error nodes. The model uses the tree in two ways:

1. **Syntax check.** Each candidate word is placed at the cursor and the code is parsed
   again.
   - If parso reports an error at the candidate, the candidate is dropped. Examples:
     `return` right after `self.`, `else` with no `if`, `return` outside a function.
   - Errors after the candidate are ignored, because they only mean the statement is
     unfinished.
2. **Names from this file.** The tree shows which names the file has defined so far: imports,
   functions, classes, parameters, assigned variables, loop and `with` targets, and
   attributes like `self.path`. These become candidates too.

Candidates come from the best n-gram (word 10-gram with back-off, its top 10) and from the
file's names. Each candidate is scored:

    score(w) = (1 − λ) · P_ngram(w) + λ · P_name · P_file(w)

- **P_ngram(w):** how often w followed this context in training.
- **P_name:** how often the word at this point is a name rather than a keyword, according to
  the same n-gram. File names get little weight where a keyword is likely, such as the start
  of a line, and a lot where a name is likely, such as after `(` or `=`.
- **P_file(w):** how often w was used in this file after the same tokens as at the cursor.
  After a `.`, only attribute and method names count.

The prediction is the highest-scoring candidate that passes the syntax check.

**Choosing λ without touching the test set:** 20% of the training files were held out as a
validation set ([evaluation/tune_ast.py](evaluation/tune_ast.py)). An n-gram was trained on
the other 80% and scored on 500 validation points for λ = 0, 0.1, …, 1. λ = 0.5 was best
(31.6% on validation, versus 26.2% for the n-gram alone), see
[ast_tuning.csv](evaluation/results/ast_tuning.csv). The test points were scored only once,
with λ = 0.5.

### Results (2,000 test points)

Each part of the model was switched on and off. With both off, the model is exactly the word
10-gram with back-off.

| Variant | Accuracy | NED | Keywords | Names |
|---|---:|---:|---:|---:|
| Word 10-gram only | 28.8% | 0.623 | 46.4% | 22.9% |
| + syntax check | 29.8% | 0.611 | 50.6% | 22.9% |
| + names from the file | 32.9% | 0.584 | 42.1% | 29.8% |
| **AST model (both)** | **34.0%** | **0.571** | 46.2% | 29.8% |

From [evaluation/results/ast_results.csv](evaluation/results/ast_results.csv). Keywords are
504 of the points, names 1,496.

- **The AST model is the most accurate model.** It is 5.2 points better than the best
  n-gram, with a lower edit distance too. The gain on validation was almost the same (+5.4),
  so the λ chosen there carried over to the test set.
- **Each part helps a different kind of word.** The syntax check only changes keywords
  (46% → 51%), because a name is almost never a syntax error. Names from the file help names
  (23% → 30%) but cost a few keywords, where a file name outranks the right keyword.
- **A context seen once makes the n-gram overconfident.** In the editor screenshot below,
  `self.pa` now suggests `path` second, where before it wasn't in the top 5. `part_path`
  stays first because the training data has `open(self.` exactly once, followed by
  `part_path` (in boltons). The n-gram is therefore "100% sure", which outweighs the file
  names.
- **Speed:** scoring the 4 variants on 2,000 points takes about 3 minutes, because each
  candidate means another parse. In the editor a suggestion takes about 1 ms in a short file,
  70 ms in a 1,500-line file, and 0.3 s in the largest file (5,600 lines).

## Editor

A small Tkinter code editor ([editor/editor.py](editor/editor.py)) that suggests the next word
while you type:

```
python -m editor.editor [file.py]
```

![The editor with the AST model suggesting words after "self.pa"](report/figures/editor_ast.png)

| Key | What it does |
|---|---|
| typing a word, or `.` | shows up to 5 suggestions under the cursor |
| Ctrl+Space | asks for suggestions anywhere |
| Up / Down | choose a suggestion |
| Tab or Enter | accept it (with no suggestions: indent / new line, keeping indentation) |
| Esc | close the suggestions |

- **Models:** the **Model** menu switches between:
  - the AST model (the default and most accurate)
  - the word 10-gram with back-off
  - the word 3-gram
  - the letter 10-gram

  Each model trains on the training files when it is first needed: about 1 second for the
  word models and the AST model (which is built on the word 10-gram), and 6 seconds for the
  letter model.
- **When it suggests:** suggestions only include words that start with the letters typed so
  far, and nothing is suggested inside strings or comments.
- **Stats:** the status bar tracks how much of the typing the suggestions did for each model:
  - words that came from a suggestion
  - share of characters that came from suggestions
  - keystrokes saved

  When the window closes, these numbers are saved to `editor/logs/` (not committed), so the
  two models can be compared.

**First impressions:**

- **n-gram models are instant**, about 0.1 ms per lookup.
- **The n-grams only know the training projects, not the file being edited.** With the word
  10-gram, `self.pa` in this example suggests `part_path`, `parse_expression`, `path_parts`,
  `parse_unary` and `parent`, all from other projects. It never suggests `path`, which the
  same file defines two lines up ([screenshot](report/figures/editor.png)).
- **The AST model fixes most of this.** In the screenshot above it suggests `path` second.
  Parameters such as `filename` are suggested as soon as you start typing them.
- **The AST model is slower in big files** (see the AST Model section above), but it's
  instant in files of a few hundred lines.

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

Rebuild the 2,000 prediction points (this regenerates the committed
`evaluation/prediction_points.csv` exactly):

```
python -m evaluation.prediction_points
```

Train and score all models. This rewrites the committed files in `evaluation/results/`:
- the 40 n-gram models take about 10 seconds and 1 GB of memory, mostly for the letter
  model's counts;
- the 4 AST variants take about 3 minutes.

Pass `ngram` or `ast` to run only one part:

```
python -m evaluation.run_eval
```

Re-run the validation that chose the AST model's λ (about 1.5 minutes; it does not use the
test points):

```
python -m evaluation.tune_ast
```

Open the editor (trains its model on the training files at startup):

```
python -m editor.editor
```

Run the tests:

```
pytest
```

## Status

In progress. Steps 0-5 are done: environment setup, the dataset and split, the
evaluation setup (tokenizer, prediction points, metrics), the letter and word n-gram
models, the editor, and the AST model, all with results. Next: Step 6, the full comparison,
plots, and the choice of the best model.
