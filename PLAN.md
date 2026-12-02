# Project Plan: Mini-Copilot (1-person option)

This is the working plan for the project. It replaces the Weekly Plan submitted on Oct 25,
which described an LLM/VS Code design. That design did not match the Option 1 requirements
(n-gram and AST models), so the project follows the option spec instead.

## Requirements (from the Option 1, 1-person spec)

1. At least 10 open-source Python projects as the dataset, with sources documented
2. 70% training / 30% testing split
3. Letter n-gram models, n = 1 to 10, with smoothing for unseen tokens
4. Word n-gram models, n = 1 to 10, with smoothing
5. AST model: truncate a file at the prediction point, let an error-tolerant parser (parso)
   fill in the missing syntax, and check the prediction for syntax compliance
6. Two metrics: accuracy (exact match) and edit distance
7. Results for every n of both n-gram models, plus the AST model
8. Pick the best model and explain why
9. Put the best model in a text editor, swap in a second model, and document the experience

## Design decisions

- **Word:** a Python identifier or keyword token (`self`, `range`, `return`, ...).
- **Prediction task:** at the start of a word, predict the whole word from the code before it.
  The editor also filters suggestions by the letters typed so far.
- **Smoothing:** Laplace (add-one). Unseen contexts back off to a shorter n. Results are
  reported with and without back-off. Without back-off, an unseen context gives no
  prediction. Ties go to the more common symbol overall.
- **Letter model decoding:** greedy, one character at a time. The first character must be
  able to start a word, and decoding stops at the first non-word character (50-character cap).
- **AST model:**
  - Candidates are the word 10-gram's top 10 plus the names the file defines (from parso's
    tree), scored by (1 − λ)·P_ngram + λ·P_name·P_file.
  - Candidates that cause a syntax error at their own position are dropped.
  - λ = 0.5 was chosen on a validation set held out from the training files, so the test
    points are only used once.
- **Editor:** suggests while a word is typed or after `.` (Ctrl+Space anywhere), filtered by
  the typed letters, and never inside strings or comments. It counts accepted suggestions,
  words typed by hand, and characters from suggestions per model, so the "swap in a second
  model" comparison has numbers behind it.
- **Dataset:** 10-12 permissively licensed Python libraries pinned to release versions,
  downloaded by a script (not committed). The repo stores the source list and the exact
  train/test file lists.
- **Split:** 70/30 by file within each project, fixed random seed.
- **Word-model tokens:** Python `tokenize` tokens. Names and operators are kept, strings and
  numbers become `<STR>`/`<NUM>`, line ends and indentation become markers, and comments
  are dropped. The letter model uses raw characters.
- **Prediction points:** 2,000 word starts sampled (seed 329) from the test files and
  committed, so every model answers the same questions.

## Steps

| Step | What | Main files | Target date |
|------|------|------------|-------------|
| 0 | Local setup: venv, .gitignore, pinned requirements, pytest | `requirements.txt`, `pytest.ini`, `tests/` | Nov 26 |
| 1 | Dataset and 70/30 split | `data/sources.csv`, `data/fetch_data.py`, `data/make_split.py`, `data/splits/` | Nov 26-27 |
| 2 | Tokenizer, fixed test points, metrics | `models/tokenize_code.py`, `evaluation/prediction_points.py`, `evaluation/metrics.py` | Nov 27 |
| 3 | Letter and word n-gram models (n = 1-10) and results | `models/ngram.py`, `evaluation/run_eval.py`, `evaluation/results/` | Nov 28 |
| 4 | Tkinter editor with an n-gram model | `editor/editor.py`, `editor/suggester.py` | Nov 28-29 |
| 5 | AST model with parso | `models/ast_model.py`, `evaluation/tune_ast.py` | Nov 29-30 |
| 6 | Full evaluation, plots, best model, second model in editor | `evaluation/plots.py`, `evaluation/simulate_typing.py`, `report/figures/`, `evaluation/results/` | Nov 30 |
| 7 | README update and presentation video | `README.md` | Dec 1 (submit by Dec 2, 1:00 PM) |
| 8 | Final report and polish | `report/` | by Dec 13 |

## Deadlines

- Project Presentation (video link): Wed Dec 2, 1:00 PM. No late submissions.
- Final Project Deliverables (PDF report + repo link): Sun Dec 13, 11:59 PM.

## Testing

Unit tests live in `tests/` and run with `pytest` from the repo root.
