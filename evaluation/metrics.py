"""Scoring for next-word predictions.

The project uses two metrics:

    accuracy                  share of predictions that exactly match the target word
    normalized edit distance  Levenshtein distance divided by the length of the longer
                              word: 0 is a perfect match and 1 means nothing in common,
                              so a near miss like "number" for "numbers" (1/7) still
                              gets partial credit

A model that makes no prediction (None) is scored as if it predicted the empty
string: it is never correct, and its normalized edit distance is 1.
"""


def levenshtein(a, b):
    """Return the minimum number of single-character inserts, deletes and
    substitutions needed to turn a into b."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,                       # delete char_a
                current[j - 1] + 1,                    # insert char_b
                previous[j - 1] + (char_a != char_b),  # substitute (free if equal)
            ))
        previous = current
    return previous[-1]


def normalized_edit_distance(prediction, target):
    """Return the Levenshtein distance scaled to [0, 1] by the longer word's length."""
    prediction = prediction or ""
    longest = max(len(prediction), len(target))
    if longest == 0:
        return 0.0
    return levenshtein(prediction, target) / longest


def summarize(predictions, targets):
    """Score a list of predictions against the target words.

    Returns a dict with n, accuracy, the mean edit distance, and the mean
    normalized edit distance.
    """
    if len(predictions) != len(targets):
        raise ValueError(f"{len(predictions)} predictions for {len(targets)} targets")
    if not targets:
        raise ValueError("nothing to score")
    n = len(targets)
    predictions = ["" if p is None else p for p in predictions]
    pairs = list(zip(predictions, targets))
    return {
        "n": n,
        "accuracy": sum(p == t for p, t in pairs) / n,
        "edit_distance": sum(levenshtein(p, t) for p, t in pairs) / n,
        "normalized_edit_distance": sum(normalized_edit_distance(p, t) for p, t in pairs) / n,
    }
