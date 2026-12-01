"""Score the n-gram and AST models on the 2,000 prediction points.

At each point, every model predicts the word from the code before it.

    n-gram  n = 1 to 10, with and without back-off, for the letter and word
            models (40 models). Each type is trained once with counts up to
            n = 10, and every (n, back-off) setting reuses those counts.
    AST     the AST model with and without each of its two parts (file names,
            syntax check). With neither, it is the word 10-gram with back-off.

Outputs (in evaluation/results/, committed):
    ngram_results.csv, ast_results.csv          one row per model: accuracy,
                                                edit distances, coverage
    ngram_predictions.csv, ast_predictions.csv  every model's prediction at
                                                every point

Usage (from the repository root, after data/fetch_data.py):
    python -m evaluation.run_eval          # both (about 3 minutes)
    python -m evaluation.run_eval ngram    # only the n-gram models (10 seconds)
    python -m evaluation.run_eval ast      # only the AST model
"""

import csv
import sys
import time
from pathlib import Path

from data.dataset import load_split, read_source
from evaluation.metrics import summarize
from evaluation.prediction_points import load_points
from models.ast_model import ASTModel
from models.ngram import MAX_N, LetterNGram, WordNGram
from models.tokenize_code import tokenize_code

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULT_FIELDS = [
    "model", "n", "backoff", "accuracy", "normalized_edit_distance",
    "edit_distance", "coverage", "points",
]


def point_contexts(points):
    """Return the context each model type sees at each point, keyed by point id.

    word:   the tokens before the point
    letter: the text before the point

    Both are cut to the last MAX_N - 1 symbols, which is all a model can use (a
    shorter one means the file starts there). The tokens come from tokenizing
    each whole file once. tests/test_tokenize.py checks that this matches
    context_tokens() on the cut-off code, which is what the editor uses.
    """
    contexts = {"word": {}, "letter": {}}
    files = {}
    for p in points:
        if p.file not in files:
            text = read_source(p.file)
            tokens = tokenize_code(text)
            word_index = {t.offset: i for i, t in enumerate(tokens) if t.is_word}
            files[p.file] = (text, tokens, word_index)
        text, tokens, word_index = files[p.file]
        i = word_index[p.offset]
        contexts["word"][p.id] = [t.text for t in tokens[max(0, i - (MAX_N - 1)):i]]
        contexts["letter"][p.id] = text[max(0, p.offset - (MAX_N - 1)):p.offset]
    return contexts


def model_name(kind, n, backoff):
    return f"{kind}_n{n}_{'backoff' if backoff else 'plain'}"


def evaluate(trained, points, contexts):
    """Score every (n, back-off) variant of each trained model.

    Returns the result rows and {model name: predictions in point order}.
    """
    targets = [p.target for p in points]
    rows, predictions = [], {}
    for kind, base in trained.items():
        for n in range(1, MAX_N + 1):
            for backoff in (False, True):
                model = base.variant(n, backoff)
                preds = [model.predict(contexts[kind][p.id]) for p in points]
                scores = summarize(preds, targets)
                rows.append({
                    "model": kind,
                    "n": n,
                    "backoff": "yes" if backoff else "no",
                    "accuracy": round(scores["accuracy"], 4),
                    "normalized_edit_distance": round(scores["normalized_edit_distance"], 4),
                    "edit_distance": round(scores["edit_distance"], 4),
                    "coverage": round(sum(p is not None for p in preds) / len(preds), 4),
                    "points": scores["n"],
                })
                predictions[model_name(kind, n, backoff)] = preds
    return rows, predictions


def write_results(rows, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(points, predictions, path):
    names = list(predictions)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "file", "target", *names])
        for i, p in enumerate(points):
            writer.writerow([p.id, p.file, p.target,
                             *("" if predictions[m][i] is None else predictions[m][i] for m in names)])


def print_table(rows):
    print(f"\n{'':8}{'':4}{'accuracy':>20}{'norm. edit distance':>24}")
    print(f"{'model':<8}{'n':>4}{'plain':>10}{'back-off':>10}{'plain':>12}{'back-off':>12}")
    by_key = {(r["model"], r["n"], r["backoff"]): r for r in rows}
    for kind in ("word", "letter"):
        for n in range(1, MAX_N + 1):
            plain, back = by_key[(kind, n, "no")], by_key[(kind, n, "yes")]
            print(f"{kind:<8}{n:>4}{plain['accuracy']:>10.1%}{back['accuracy']:>10.1%}"
                  f"{plain['normalized_edit_distance']:>12.3f}{back['normalized_edit_distance']:>12.3f}")


# (file names, syntax check) for each AST variant; the last one is the full model.
AST_VARIANTS = {
    "ngram_only": (False, False),
    "syntax_check": (False, True),
    "file_names": (True, False),
    "file_names+syntax_check": (True, True),
}


def evaluate_ast(model, points, contexts):
    """Score every AST variant; returns the result rows and {variant: predictions}.

    The loop goes point by point, so the variants share each point's parse.
    """
    predictions = {name: [] for name in AST_VARIANTS}
    texts = {}
    for p in points:
        if p.file not in texts:
            texts[p.file] = read_source(p.file)
        prefix = texts[p.file][:p.offset]
        for name, (use_names, check) in AST_VARIANTS.items():
            variant = model.variant(use_file_names=use_names, check_syntax=check)
            predictions[name].append(variant.predict(prefix, contexts["word"][p.id]))
    targets = [p.target for p in points]
    rows = []
    for name, (use_names, check) in AST_VARIANTS.items():
        preds = predictions[name]
        scores = summarize(preds, targets)
        rows.append({
            "variant": name,
            "file_names": "yes" if use_names else "no",
            "syntax_check": "yes" if check else "no",
            "accuracy": round(scores["accuracy"], 4),
            "normalized_edit_distance": round(scores["normalized_edit_distance"], 4),
            "edit_distance": round(scores["edit_distance"], 4),
            "coverage": round(sum(p is not None for p in preds) / len(preds), 4),
            "points": scores["n"],
        })
    return rows, predictions


def print_ast_table(rows, points, predictions):
    keyword_ids = [i for i, p in enumerate(points) if p.is_keyword]
    name_ids = [i for i, p in enumerate(points) if not p.is_keyword]

    def share(preds, ids):
        return sum(preds[i] == points[i].target for i in ids) / len(ids)

    print(f"\n{'AST variant':<26}{'accuracy':>9}{'NED':>8}{'keywords':>10}{'names':>8}")
    for r in rows:
        preds = predictions[r["variant"]]
        print(f"{r['variant']:<26}{r['accuracy']:>9.1%}{r['normalized_edit_distance']:>8.3f}"
              f"{share(preds, keyword_ids):>10.1%}{share(preds, name_ids):>8.1%}")


def run_ngrams(points, contexts, codes):
    trained = {}
    for kind, cls in (("word", WordNGram), ("letter", LetterNGram)):
        start = time.perf_counter()
        trained[kind] = cls.train(codes, n=MAX_N, max_n=MAX_N)
        print(f"Trained the {kind} model (counts up to n = {MAX_N}) "
              f"in {time.perf_counter() - start:.0f}s.")
    start = time.perf_counter()
    rows, predictions = evaluate(trained, points, contexts)
    print(f"Scored {len(rows)} n-gram models on {len(points):,} points "
          f"in {time.perf_counter() - start:.0f}s.")
    write_results(rows, RESULTS_DIR / "ngram_results.csv")
    write_predictions(points, predictions, RESULTS_DIR / "ngram_predictions.csv")
    print_table(rows)
    print("\nSaved evaluation/results/ngram_results.csv and ngram_predictions.csv")


def run_ast(points, contexts, codes):
    start = time.perf_counter()
    model = ASTModel.train(codes)
    rows, predictions = evaluate_ast(model, points, contexts)
    print(f"\nScored {len(rows)} AST variants on {len(points):,} points "
          f"in {time.perf_counter() - start:.0f}s.")
    write_results(rows, RESULTS_DIR / "ast_results.csv")
    write_predictions(points, predictions, RESULTS_DIR / "ast_predictions.csv")
    print_ast_table(rows, points, predictions)
    print("\nSaved evaluation/results/ast_results.csv and ast_predictions.csv")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    which = argv[0] if argv else "all"
    if which not in ("all", "ngram", "ast"):
        sys.exit("usage: python -m evaluation.run_eval [all|ngram|ast]")
    points = load_points()
    contexts = point_contexts(points)
    codes = [read_source(rel) for rel in load_split("train")]
    RESULTS_DIR.mkdir(exist_ok=True)
    if which in ("all", "ngram"):
        run_ngrams(points, contexts, codes)
    if which in ("all", "ast"):
        run_ast(points, contexts, codes)


if __name__ == "__main__":
    main()
