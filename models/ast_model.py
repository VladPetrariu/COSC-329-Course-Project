"""AST model: next-word prediction that uses the code's syntax tree.

The code before the cursor is parsed with parso, an error-tolerant Python
parser. parso builds a syntax tree (AST) even though the code is cut off
mid-statement: it fills the gap with error nodes and carries on. The model uses
the tree in two ways:

1. Names from this file. The tree shows which names the file has defined so
   far: imports, functions, classes, parameters, assigned variables, loop and
   with targets, and attributes such as self.path. They become candidates.
2. Syntax check. Each candidate is placed at the cursor and the code is parsed
   again. If parso reports a syntax error at the candidate itself (like
   "return" right after "self."), the candidate is dropped. Errors after it are
   expected: they only mean the statement is unfinished.

Candidates come from the word n-gram (10-gram with back-off, the best n-gram)
and from the file's defined names, and each gets a score:

    score(w) = (1 - λ) * P_ngram(w) + λ * P_name * P_file(w)

    P_ngram(w)  the share of times w followed the context in training
                (WordNGram.scores)
    P_name      how often the word at this point is a name rather than a
                keyword, by the same n-gram. File names get little weight
                where a keyword is likely (like the start of a line) and a lot
                where a name is (like after "(" or "=").
    P_file(w)   how often w is used in this file after the same two tokens as
                at the cursor; if no defined name followed those two, the same
                last token; if none followed that either, w's share of all uses
                of defined names. Right after a ".", only attribute and method
                names count.

λ is LOCAL_WEIGHT, chosen on a validation set held out from the training files
(evaluation/tune_ast.py), never on the test points.

The prediction is the highest-scoring candidate that passes the syntax check.
If none passes, it is the highest-scoring candidate anyway.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import parso
from parso.tree import search_ancestor

from models.ngram import MAX_N, WordNGram
from models.tokenize_code import NEWLINE, NUMBER, STRING, context_tokens

LOCAL_WEIGHT = 0.5      # λ: the value evaluation/tune_ast.py picks
NGRAM_CANDIDATES = 10   # words taken from the n-gram for each prediction
MAX_CHECKS = 30         # candidates syntax-checked at most, per prediction

_GRAMMAR = parso.load_grammar()


@dataclass(frozen=True)
class FileNames:
    """The names a piece of code defines, and where it uses them."""
    names: dict        # name -> uses, for names usable on their own (imports, variables, ...)
    attributes: dict   # name -> uses, for names used after a "." (self.x = ..., methods)
    follows: dict      # (token,) or (token, token) -> Counter of defined names right after
    last: tuple        # the last two tokens of the code, the cursor's context


def _leaves(node):
    leaf = node.get_first_leaf()
    while leaf is not None:
        yield leaf
        leaf = leaf.get_next_leaf()


def _token(leaf):
    """A leaf as a token like the n-gram's: strings and numbers become placeholders."""
    if leaf.type == "string" or leaf.type.startswith("fstring"):
        return STRING
    if leaf.type == "number":
        return NUMBER
    if leaf.type == "newline":
        return NEWLINE
    return leaf.value


def _is_attribute(name):
    """True if a defined name is used after a "." (an attribute, method or class variable)."""
    if name.parent.type == "trailer":          # self.path = ...
        return True
    start = name.parent if name.parent.type in ("funcdef", "classdef") else name
    scope = search_ancestor(start, "funcdef", "classdef")
    return scope is not None and scope.type == "classdef"


@lru_cache(maxsize=8)
def file_names(code):
    """Return the names defined in the code, read from its parso syntax tree."""
    uses = Counter()
    plain, attributes = set(), set()
    occurrences = []            # (name, token before the one before, token before)
    before = ("", "")
    for leaf in _leaves(_GRAMMAR.parse(code)):
        if leaf.type == "endmarker":
            continue
        if leaf.type == "name":
            uses[leaf.value] += 1
            occurrences.append((leaf.value, *before))
            try:
                if leaf.is_definition():
                    (attributes if _is_attribute(leaf) else plain).add(leaf.value)
            except (AttributeError, TypeError):  # odd fragments in the cut-off part
                pass
        before = (before[1], _token(leaf))
    follows = defaultdict(Counter)
    for name, two_back, one_back in occurrences:
        if name in plain or name in attributes:
            follows[(two_back, one_back)][name] += 1
            follows[(one_back,)][name] += 1
    return FileNames(
        names={w: uses[w] for w in sorted(plain)},
        attributes={w: uses[w] for w in sorted(attributes)},
        follows=dict(follows),
        last=before,
    )


def file_probabilities(names, partial=""):
    """P_file: {name: probability} for the defined names that could come next."""
    pool = names.attributes if names.last[1] == "." else names.names
    for context in (names.last, names.last[1:]):
        counts = names.follows.get(context, {})
        matching = {w: c for w, c in counts.items() if w in pool and w.startswith(partial)}
        if matching:
            total = sum(c for w, c in counts.items() if w in pool)
            return {w: c / total for w, c in matching.items()}
    total = sum(pool.values())
    return {w: c / total for w, c in pool.items() if w.startswith(partial)}


@lru_cache(maxsize=128)
def fits_syntax(prefix, word):
    """True unless parso reports a syntax error at word when it follows prefix."""
    line = prefix.count("\n") + 1
    col = len(prefix) - (prefix.rfind("\n") + 1)
    end = col + len(word)
    module = _GRAMMAR.parse(prefix + word)
    # An error counts against the word if it starts inside the word, or if its
    # message names the word, like "'return' outside function": parso reports
    # those at the start of the enclosing block instead. Errors after the word
    # only mean the statement is unfinished.
    quoted = f"'{word}'"
    return not any(
        (issue.start_pos[0] == line and col <= issue.start_pos[1] < end)
        or quoted in issue.message
        for issue in _GRAMMAR.iter_errors(module)
    )


class ASTModel:
    """Word n-gram candidates plus the file's own names, checked against the syntax tree."""

    def __init__(self, ngram, use_file_names=True, check_syntax=True, local_weight=LOCAL_WEIGHT):
        self.ngram = ngram
        self.use_file_names = use_file_names
        self.check_syntax = check_syntax
        self.local_weight = local_weight if use_file_names else 0.0

    @classmethod
    def train(cls, codes, **settings):
        """Train the underlying word 10-gram (with back-off) on source code strings."""
        return cls(WordNGram.train(codes, n=MAX_N, max_n=MAX_N), **settings)

    def variant(self, use_file_names=True, check_syntax=True, local_weight=LOCAL_WEIGHT):
        """Return a model with other settings that shares the trained n-gram."""
        return ASTModel(self.ngram, use_file_names, check_syntax, local_weight)

    def ranked_candidates(self, prefix, tokens=None, partial=""):
        """Return candidate words starting with partial, best score first.

        prefix is the code before the word. tokens, if given, must be
        context_tokens(prefix) or its last 9 tokens (the evaluation passes them
        to save time).
        """
        tokens = context_tokens(prefix) if tokens is None else tokens
        weight = self.local_weight
        scores = {w: (1 - weight) * s
                  for w, s in self.ngram.scores(tokens, NGRAM_CANDIDATES, partial).items()}
        if self.use_file_names and weight > 0:
            name_share = self.ngram.name_share(tokens)
            for word, p in file_probabilities(file_names(prefix), partial).items():
                scores[word] = scores.get(word, 0.0) + weight * name_share * p
        # Sorting is stable, so equal scores keep the n-gram's order.
        return sorted(scores, key=lambda w: -scores[w])

    def suggest(self, prefix, k=5, partial="", tokens=None):
        """Return up to k candidates that pass the syntax check, best first."""
        suggestions = []
        for word in self.ranked_candidates(prefix, tokens, partial)[:MAX_CHECKS]:
            if not self.check_syntax or fits_syntax(prefix, word):
                suggestions.append(word)
                if len(suggestions) == k:
                    break
        return suggestions

    def predict(self, prefix, tokens=None):
        """Return the predicted word starting right after prefix, or None."""
        suggestions = self.suggest(prefix, k=1, tokens=tokens)
        if suggestions:
            return suggestions[0]
        ranked = self.ranked_candidates(prefix, tokens)
        return ranked[0] if ranked else None
