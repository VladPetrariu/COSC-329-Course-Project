# Mini-Copilot

COSC 329 Learning Analytics – Term Project (Option 1: Mini-Copilot)

Vlad Petrariu (solo) - 76370956

## Overview

A small code-completion tool for Python that predicts the next word while the user types. The project compares letter n-gram, word n-gram, and AST-based models on a dataset of open-source Python projects, then puts the best model into a basic text editor to test the coding experience.

## Results at a Glance

![The AST model predicts the most words](report/figures/model_comparison.png)

| Model (best setting) | Accuracy | Normalized edit distance | Keystrokes saved in the editor* |
|---|---:|---:|---:|
| Letter 10-gram, back-off | 24.9% | 0.649 | 44.3% |
| Word 10-gram, back-off | 28.8% | 0.623 | 47.8% |
| **AST model** | **34.0%** | **0.571** | **53.2%** |

Accuracy and edit distance are measured on the same 2,000 words from the test files.
*Keystrokes saved is the share of the letters inside words that the editor's suggestions
typed instead, measured by the [typing robot](#comparing-models-in-the-editor).

**Best model: the AST model** (see [Best Model](#best-model)). It is a word 10-gram whose
candidates are checked against Python's syntax and mixed with the names the file itself
defines.

## Project Requirements

What the project spec (Option 1, 1-person) asks for, and where each part is:

| Requirement | Where |
|---|---|
| 10+ open-source projects in one language, sources documented | [Dataset Sources](#dataset-sources): 11 Python libraries |
| 70% training / 30% testing split | [Dataset Sources](#dataset-sources): 139 / 61 files |
| Letter n-gram, n = 1 to 10, with smoothing | [N-gram Models](#n-gram-models): Laplace smoothing, with and without back-off |
| Word n-gram, n = 1 to 10, with smoothing | [N-gram Models](#n-gram-models) |
| AST model: truncate the file, error-tolerant parser, check syntax compliance | [AST Model](#ast-model): parso |
| Accuracy and edit distance as the two metrics | [Evaluation Setup](#evaluation-setup) |
| Results for every n and for the AST model | [N-gram results](#results-2000-test-points), [AST results](#results-2000-test-points-1) |
| Identify the best model and explain the choice | [Best Model](#best-model) |
| Best model in a text editor; swap in a second model; document the experience | [Editor](#editor), [Which model is better in the editor](#which-model-is-better-in-the-editor) |
| What else is missing? | [What's Missing](#whats-missing) |
| Tests and testing criteria | [Testing](#testing) |
| Project and bug status | [Status](#status) |

See [PLAN.md](PLAN.md) for the step-by-step plan and the design decisions.

## Repository Structure

```
data/                 source list, download script, train/test split
  sources.csv           the 11 projects, pinned to release tags and commits
  splits/               the train and test file lists (committed)
models/
  tokenize_code.py      code -> tokens, also for cut-off code
  ngram.py              letter and word n-gram models
  ast_model.py          the AST model (parso)
evaluation/
  prediction_points.py  the 2,000 test points (committed CSV)
  metrics.py            accuracy and normalized edit distance
  run_eval.py           scores every model
  tune_ast.py           picks the AST model's λ on a validation set
  simulate_typing.py    the typing robot
  plots.py              the charts
  results/              all results as CSV (committed)
editor/               the Tkinter editor and its suggestion logic
report/figures/       charts and screenshots
tests/                unit tests (pytest)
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

![N-gram accuracy by context length](report/figures/ngram_accuracy.png)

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

Observations:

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

![What each part of the AST model adds](report/figures/ast_parts.png)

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

## Best Model

**The AST model is the best model**, and it is the editor's default. The reasons:

1. **It is the most accurate.** It predicts 34.0% of the test words exactly, versus 28.8% for
   the best word n-gram and 24.9% for the best letter n-gram. It also has the lowest
   normalized edit distance (0.571), so even its misses are closer to the right word.
2. **It improves where the n-grams are weakest.** Names make up three quarters of the test
   words. They went from 22.9% to 29.8%, because the model knows the names the file has
   defined. The syntax check keeps it from suggesting keywords that can't go there.
3. **The gain is not tuned to the test set.** Its one setting, λ, was chosen on files held out
   from training, and the gain there (+5.4 points) matched the gain on the test set (+5.2).
4. **It helps most in the editor.** In the typing robot comparison it saved the most
   keystrokes (53.2% of the letters inside words, versus 47.8% for the word 10-gram). The
   right word also appeared after fewer letters (1.07 on average, versus 1.17).

**What it costs:**

- **It is slower and more complex.** Every suggestion parses the code again: about 1 ms in a
  short file, but 0.3 s in a 5,600-line file. The n-grams answer in about 0.1 ms anywhere.
- **The n-gram's confidence is not adjusted.** A context seen once in training still counts
  as "certain" (the `part_path` example above).
- **It costs some keywords.** It gets 46.2% of keywords right, versus 50.6% for the syntax
  check alone, because file names sometimes outrank the right keyword.

**Second model for the editor comparison: the word 10-gram with back-off.** It is the best
n-gram, it is instant, and it is exactly the AST model with both of its parts switched off.
That makes it the clearest contrast for what reading the file's structure adds.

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
  The file's own parameters, such as `target_width` or `cart_items`, are suggested as soon
  as you start typing them.
- **The AST model is slower in big files** (see the AST Model section above), but it's
  instant in files of a few hundred lines.

### Comparing models in the editor

To compare the models in the editor objectively, a **typing robot**
([evaluation/simulate_typing.py](evaluation/simulate_typing.py)) re-types code from the test
files through the editor's own suggestion code:

- It types the first 100 lines of 10 test files, picked with seed 329 (35,167 characters,
  1,479 words).
- It types one character at a time. Whenever the word it is about to type is in the
  suggestion list, it accepts it with Down presses plus Tab, as long as that takes fewer keys
  than finishing the word by hand.
- It never presses Ctrl+Space, and everything else is typed by hand, including indentation.

![Keystrokes the typing robot saved](report/figures/typing_robot.png)

| Editor model | Keys saved (all characters) | Keys saved (letters in words) | Words finished from the list | First suggestion used | Letters typed first |
|---|---:|---:|---:|---:|---:|
| **AST model** | **13.7%** | **53.2%** | **79.1%** | 81.7% | **1.07** |
| Word 10-gram | 12.3% | 47.8% | 75.4% | 78.6% | 1.17 |
| Word 3-gram | 12.0% | 46.8% | 75.3% | 75.6% | 1.20 |
| Letter 10-gram | 11.4% | 44.3% | 75.0% | 83.2% | 1.96 |

From [evaluation/results/typing_simulation.csv](evaluation/results/typing_simulation.csv).

- **Every model saves a lot of typing in the editor:** about half of the letters inside words.
  That is because the list shows 5 words and narrows as letters are typed, so the right word
  usually appears after one letter.
- **The AST model still saves the most.** It saves 11% more keystrokes than the word 10-gram,
  and the right word appears sooner.
- **The letter model needs about two letters typed before the right word shows up**, compared
  with about one for the others. It has to spell every word out, so a list of 5 covers fewer
  different words.
- **The share of all characters saved is lower (11–14%)**, because docstrings, comments,
  strings and spaces make up most of the code, and no model can write those.

### Which model is better in the editor?

The two models compared are the **AST model** (the best model) and the **word 10-gram with
back-off** (the second model). The word 10-gram is exactly the AST model with both of its
parts switched off.

**The AST model is better for writing code**, for three reasons:

- **It knows the names in the file you are writing.** The word 10-gram only knows the
  training projects. Examples:
  - In `def total_price(cart_items):`, typing `for item in cart_` gets `cart_items` from
    the AST model and no suggestion at all from the word 10-gram.
  - In `def resize(image, target_width):`, typing `target_` gets `target_width` first from
    the AST model. The word 10-gram only offers `target_type`, `target_kwonly` and other
    names from the training projects.
  - `self.pa` gets `path` from the AST model, while the word 10-gram's top 5 are all names
    from other projects.
- **It doesn't suggest keywords that can't go there**, such as `return` right after `self.`.
- **It saves more typing:** 53.2% of the letters in words versus 47.8%, and the right word
  shows up after about one letter.

**The word 10-gram still has advantages:**

- It is instant even in very large files. The AST model re-parses the file for every
  suggestion, which is noticeable (about 0.3 s) in a 5,600-line file.
- It is a little better at keywords and common library patterns, where the file's own names
  only get in the way.

## What's Missing

Compared with a real code assistant, this one is missing:

- **Knowledge beyond the current file.** It doesn't know what an imported module or object
  actually contains. After `os.` it suggests what usually followed `os.` in training, not
  `os`'s real contents. Real editors use static analysis and type information for this.
- **More than one word at a time.** It completes a single word. Assistants like GitHub
  Copilot suggest whole lines or blocks.
- **Learning from the user.** Accepted and ignored suggestions don't change the model. A
  cache of the user's own recent choices would help, the same way the file's names did.
- **Better-calibrated probabilities.** Laplace smoothing with simple back-off treats a context
  seen once in training as certain (the `part_path` example). Smoothing that accounts for how
  often a context was seen, such as Kneser-Ney, would rank these better.
- **Speed in large files.** Re-parsing the whole file for each candidate is slow in big
  files. Incremental parsing (parso has a diff parser) would only re-parse the changed part.
- **Help inside strings and comments**, such as docstrings, where it deliberately suggests
  nothing.
- **More data.** About 60,000 lines of training code is small. Most identifier misses are
  names the model never saw.

## Testing

Two kinds of testing, with different criteria:

**1. Unit tests: every test passes.** There are 119 tests in [tests/](tests/); run them with
`pytest`. Eight of them need the downloaded dataset and are skipped without it. Most model
tests train on a few lines of code, so the expected counts and predictions can be checked by
hand.

| Test file | What it checks |
|---|---|
| `test_setup.py` | Python version; parso parses cut-off code; Tkinter is available |
| `test_split.py` | 10+ sources with pinned commits; the 70/30 split is deterministic with no overlap; every project is in both sets; every file is valid Python; the committed split matches a fresh rebuild |
| `test_tokenize.py` | token rules (names, operators, `<STR>`, `<NUM>`, indentation, f-strings); cut-off code gives exactly the same tokens as the full file, at every word and at the prediction points |
| `test_metrics.py` | Levenshtein distances (`kitten` → `sitting` = 3); normalized edit distance stays in [0, 1]; a missing prediction scores 1 |
| `test_prediction_points.py` | the 2,000 points are unique, in test files, and each starts its target word; the committed CSV matches a fresh rebuild |
| `test_ngram.py` | counts, Laplace probabilities (for example (2 + 1) / (3 + 3)), back-off, tie-breaking, padding, letter-by-letter spelling, the word-length cap |
| `test_run_eval.py` | all 40 n-gram settings are scored; the committed word results match a fresh run exactly |
| `test_ast_model.py` | the syntax check on valid and invalid words (`self.return`, `else` without `if`, `return` outside a function); names found in the tree; the scoring; λ matches the validation run; the AST model with both parts off equals the word 10-gram |
| `test_suggester.py`, `test_editor.py` | editor behavior: suggestions while typing and after `.`; nothing in comments or strings; Tab, Enter, Esc and the arrow keys; switching models; the session stats; open and save |
| `test_results.py` | the typing robot's keystroke counting; the charts are drawn; the committed robot results |

**2. Model tests: accuracy and edit distance on held-out data.**

- Every model is scored on the same 2,000 prediction points from the test files, which no
  model saw in training.
- The AST model's one setting (λ) was chosen on a separate validation set made of held-out
  training files, so the test points were used only for the final score.

The data behind all of this is committed:
- the source list ([data/sources.csv](data/sources.csv)) and the train/test file lists
  ([data/splits/](data/splits/));
- the prediction points ([evaluation/prediction_points.csv](evaluation/prediction_points.csv));
- every result, including each model's prediction at each point
  ([evaluation/results/](evaluation/results/)).

**Reproducibility checks:** downloading the data again, rebuilding the split and the
prediction points, and rerunning the evaluation and the typing robot all gave byte-identical
files.

## Use of AI Tools

This project was built with the help of **Claude Code** (Anthropic's AI coding assistant), as
the course syllabus allows for programming work:

- The assistant proposed the step-by-step plan, wrote most of the code, tests and this
  README, and ran the experiments.
- Before each step was built, the assistant summarized what it would build and how. I
  reviewed and approved each step, and checked the results.

## Setup

Requires Python 3.10 or newer with Tkinter (developed on 3.14 on Windows, and also run on
macOS with Python 3.13). From the repository root:

```
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Tkinter:**
- The editor needs it. The installers from python.org include it on Windows and macOS.
- **Homebrew's Python on macOS does not include it.** If the editor stops with
  `No module named '_tkinter'`, install Python from python.org and build the virtual
  environment with it:

  ```
  /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -m venv .venv
  ```

  (Alternatively, run `brew install python-tk@3.13`.)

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

Run the typing robot (about 40 seconds), then redraw the charts in `report/figures/` from
the committed results:

```
python -m evaluation.simulate_typing
python -m evaluation.plots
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

**Complete.** Every part of the project spec is implemented, tested (119 unit tests) and
documented above. The presentation video and the final report are submitted separately.

**Changes from the original plan:** the weekly plan submitted on Oct 25 described a
different design (an LLM inside VS Code). It didn't match the Option 1 requirements
(n-gram and AST models), so it was replaced by [PLAN.md](PLAN.md). The folders follow that
plan's steps:

| Step | Folder |
|---|---|
| Dataset and split | `data/` |
| Tokens, metrics, test points | `models/tokenize_code.py` and `evaluation/` |
| n-gram models | `models/ngram.py` |
| Editor | `editor/` |
| AST model | `models/ast_model.py` |
| Comparison and charts | `evaluation/` and `report/figures/` |

**Known bugs and limitations:**

- **An unclosed string or a broken indentation above the cursor stops suggestions** until
  it's fixed. The tokenizer can't read past the error, so the editor treats the cursor as
  not being in code.
- **The AST model is slow in very large files**, about 0.3 s per suggestion at 5,600 lines,
  because it re-parses the whole file for every candidate.
- **A context seen only once in training counts as certain.** For example, `part_path` ranks
  above the file's own `path` after `open(self.`.
- **Training the letter model takes about 6 seconds and a lot of memory**, about 0.7 GB in
  the editor and 1 GB during the full evaluation. That is why the editor trains it only when
  it is chosen.
- **The editor's session stats only count printable characters typed and suggestions
  accepted.** Undo, paste and deletions aren't counted.
- **The editor is deliberately basic:** no syntax highlighting, and one file at a time.
