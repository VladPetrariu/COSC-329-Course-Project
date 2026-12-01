"""Choose the AST model's mixing weight λ on a validation set, never on the test points.

20% of the training files are held out (seed 329). A word 10-gram is trained on
the other 80%, and 500 prediction points are sampled from the held-out files the
same way the test points are sampled from the test files. The AST model with
file names is scored on them for λ = 0, 0.1, ..., 1, with and without the syntax
check. The λ with the best accuracy (with the syntax check) is the one to put in
models/ast_model.py as LOCAL_WEIGHT.

Output: evaluation/results/ast_tuning.csv

Usage (from the repository root, after data/fetch_data.py):
    python -m evaluation.tune_ast
"""

import csv
import random
import time

from data.dataset import load_split, read_source
from evaluation.metrics import summarize
from evaluation.prediction_points import SEED, build_points, candidate_points
from evaluation.run_eval import RESULTS_DIR, point_contexts
from models.ast_model import ASTModel

VALIDATION_SHARE = 0.2
N_VALIDATION_POINTS = 500
WEIGHTS = [i / 10 for i in range(11)]
TUNING_CSV = RESULTS_DIR / "ast_tuning.csv"


def validation_split(train_files, share=VALIDATION_SHARE, seed=SEED):
    """Split the training files into (files to train on, held-out files)."""
    files = sorted(train_files)
    held_out = set(random.Random(seed).sample(files, round(len(files) * share)))
    return [f for f in files if f not in held_out], sorted(held_out)


def score_weights(model, points, contexts):
    """Score every (λ, syntax check) setting; return one row per setting."""
    texts = {}
    settings = [(w, check) for check in (False, True) for w in WEIGHTS]
    predictions = {s: [] for s in settings}
    for p in points:
        if p.file not in texts:
            texts[p.file] = read_source(p.file)
        prefix = texts[p.file][:p.offset]
        tokens = contexts["word"][p.id]
        for weight, check in settings:
            settings_model = model.variant(use_file_names=True, check_syntax=check, local_weight=weight)
            predictions[(weight, check)].append(settings_model.predict(prefix, tokens))
    targets = [p.target for p in points]
    rows = []
    for (weight, check), preds in predictions.items():
        scores = summarize(preds, targets)
        rows.append({
            "local_weight": weight,
            "syntax_check": "yes" if check else "no",
            "accuracy": round(scores["accuracy"], 4),
            "normalized_edit_distance": round(scores["normalized_edit_distance"], 4),
            "points": scores["n"],
        })
    return rows


def best_weight(rows):
    """The λ with the best accuracy with the syntax check (the smaller λ on a tie)."""
    checked = [r for r in rows if r["syntax_check"] == "yes"]
    return max(checked, key=lambda r: (r["accuracy"], -r["local_weight"]))["local_weight"]


def main():
    fit_files, held_out = validation_split(load_split("train"))
    start = time.perf_counter()
    model = ASTModel.train([read_source(f) for f in fit_files])
    points = build_points(candidate_points(held_out), n=N_VALIDATION_POINTS, seed=SEED)
    print(f"Trained on {len(fit_files)} training files; {len(points)} validation points "
          f"from {len(held_out)} held-out files.")
    rows = score_weights(model, points, point_contexts(points))
    print(f"Scored {len(rows)} settings in {time.perf_counter() - start:.0f}s.\n")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(TUNING_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'weight':>6}{'no syntax check':>18}{'syntax check':>15}")
    by_key = {(r["local_weight"], r["syntax_check"]): r for r in rows}
    for w in WEIGHTS:
        print(f"{w:>6.1f}{by_key[(w, 'no')]['accuracy']:>18.1%}{by_key[(w, 'yes')]['accuracy']:>15.1%}")
    print(f"\nBest weight: {best_weight(rows)} (LOCAL_WEIGHT in models/ast_model.py should match)")
    print(f"Saved {TUNING_CSV.relative_to(RESULTS_DIR.parent.parent).as_posix()}")


if __name__ == "__main__":
    main()
