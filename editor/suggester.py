"""The editor's suggestion logic, kept apart from the window so it can be tested.

A Suggester wraps one trained model. Given all the text before the cursor, it
returns the word being typed (the partial word) and up to k words that start
with it. SessionStats counts how much of the typing the suggestions did, which
is what the editor's status bar shows and what gets saved to editor/logs/.
"""

import csv
import time
from dataclasses import dataclass, fields
from pathlib import Path

from data.dataset import load_split, read_source
from models.ast_model import ASTModel
from models.ngram import MAX_N, LetterNGram, WordNGram
from models.tokenize_code import cursor_context, split_partial_word

LOG_DIR = Path(__file__).resolve().parent / "logs"


@dataclass(frozen=True)
class ModelChoice:
    label: str     # shown in the Model menu
    kind: str      # "ast", "word" or "letter"
    n: int
    backoff: bool = True


# The first one is the default: the most accurate model (Step 5).
CHOICES = (
    ModelChoice("AST model (most accurate)", "ast", 10),
    ModelChoice("Word 10-gram", "word", 10),
    ModelChoice("Word 3-gram", "word", 3),
    ModelChoice("Letter 10-gram", "letter", 10),
)
BASE_MODEL_CLASSES = {"word": WordNGram, "letter": LetterNGram}
# The trained counts each kind of model is built on (the AST model uses the word n-gram).
BASE_KIND = {"ast": "word", "word": "word", "letter": "letter"}


def is_word_char(char):
    """True for a letter, digit or underscore."""
    return ("_" + char).isidentifier()


def train_base_model(kind, codes=None):
    """Train a "word" or "letter" model on the training files, with counts up to
    n = 10, so any n can be used through variant()."""
    if codes is None:
        codes = [read_source(rel) for rel in load_split("train")]
    return BASE_MODEL_CLASSES[kind].train(codes, n=MAX_N, max_n=MAX_N)


def build_model(choice, base):
    """Return the model for a menu choice, built on its trained base model."""
    if choice.kind == "ast":
        return ASTModel(base.variant(MAX_N, backoff=True))
    return base.variant(choice.n, choice.backoff)


class Suggester:
    """Turns the text before the cursor into word suggestions from one model."""

    def __init__(self, kind, model, k=5):
        self.kind = kind
        self.model = model
        self.k = k

    def suggest(self, text_before_cursor, force=False):
        """Return (partial, suggestions) for a cursor at the end of the text.

        Suggestions come while a word is being typed or right after a ".";
        force=True (Ctrl+Space) asks anywhere. Nothing is suggested inside
        strings and comments, and a word that is already typed in full is left
        out.
        """
        prefix, partial = split_partial_word(text_before_cursor)
        if not (force or partial or prefix.endswith(".")):
            return partial, []
        tokens, in_code = cursor_context(prefix)
        if not in_code:
            return partial, []
        k = self.k + 1  # one spare, in case the typed word itself is suggested
        if self.kind == "word":
            words = self.model.suggest(tokens, k=k, partial=partial)
        elif self.kind == "ast":
            words = self.model.suggest(prefix, k=k, partial=partial, tokens=tokens)
        else:
            words = self.model.suggest(prefix, k=k, partial=partial)
        return partial, [w for w in words if w != partial][:self.k]


@dataclass
class SessionStats:
    """How someone typed with one model, for documenting the editor experience."""

    typed_chars: int = 0       # printable characters typed by hand
    suggested_chars: int = 0   # characters inserted by accepted suggestions
    accepted: int = 0          # suggestions accepted
    accepted_top: int = 0      # of those, how many were the first suggestion
    typed_words: int = 0       # words finished by hand, without a suggestion

    def record_accept(self, word, partial, rank):
        self.accepted += 1
        self.accepted_top += rank == 0
        self.suggested_chars += len(word) - len(partial)

    @property
    def words(self):
        return self.accepted + self.typed_words

    @property
    def accept_rate(self):
        """Share of finished words that came from a suggestion."""
        return self.accepted / self.words if self.words else 0.0

    @property
    def suggested_share(self):
        """Share of the characters written that came from suggestions."""
        total = self.typed_chars + self.suggested_chars
        return self.suggested_chars / total if total else 0.0

    @property
    def keystrokes_saved(self):
        """Characters inserted by suggestions, minus the one key it takes to accept."""
        return self.suggested_chars - self.accepted

    def is_empty(self):
        return self.typed_chars == 0 and self.accepted == 0

    def summary(self):
        return (f"Suggestions: {self.accepted} of {self.words} words ({self.accept_rate:.0%}), "
                f"{self.suggested_share:.0%} of characters, "
                f"{self.keystrokes_saved} keystrokes saved")


def save_session_log(stats_by_model, directory=LOG_DIR):
    """Write one CSV row per model that was used; return the path, or None if
    nothing was typed."""
    used = {label: s for label, s in stats_by_model.items() if not s.is_empty()}
    if not used:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / time.strftime("session_%Y%m%d_%H%M%S.csv")
    names = [f.name for f in fields(SessionStats)]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", *names, "accept_rate", "suggested_share", "keystrokes_saved"])
        for label, s in used.items():
            writer.writerow([label, *(getattr(s, n) for n in names),
                             round(s.accept_rate, 4), round(s.suggested_share, 4),
                             s.keystrokes_saved])
    return path
