"""Typing robot: how many keystrokes would each model save in the editor?

The robot re-types code from the test files the way someone using the editor
would if they knew exactly what to write. It types one character at a time.
Whenever the editor would show suggestions (while a word is being typed, or
right after a "."), it looks for the word it is about to type in the list. If
the word is there, it accepts it with Down presses plus Tab, as long as that
takes fewer keys than typing the rest of the word. It never presses Ctrl+Space,
and every other character (including indentation) is typed by hand.

The suggestions come from the editor's own code (editor/suggester.py), so the
robot sees exactly what the editor would show, for every model in its Model
menu.

Files: 10 test files with at least 100 lines, picked with seed 329. The robot
types the first 100 lines of each, which keeps the AST model's parsing quick.

Output: evaluation/results/typing_simulation.csv

Usage (from the repository root, after data/fetch_data.py):
    python -m evaluation.simulate_typing
"""

import csv
import random
import time
from dataclasses import dataclass

from data.dataset import load_split, read_source
from editor.suggester import BASE_KIND, CHOICES, Suggester, build_model, train_base_model
from evaluation.run_eval import RESULTS_DIR
from models.tokenize_code import tokenize_code

SEED = 329
N_FILES = 10
LINES_PER_FILE = 100
SUGGESTIONS = 5  # as many as the editor shows
SIMULATION_CSV = RESULTS_DIR / "typing_simulation.csv"


@dataclass
class TypingStats:
    characters: int = 0             # characters in the code typed
    keystrokes: int = 0             # keys the robot pressed, with suggestions
    words: int = 0                  # identifiers and keywords in the code
    word_characters: int = 0        # characters inside those words
    accepted: int = 0               # words finished by accepting a suggestion
    accepted_first: int = 0         # of those, the first suggestion (Tab only)
    letters_before_accept: int = 0  # letters typed before accepting, summed

    @property
    def saved(self):
        return self.characters - self.keystrokes

    @property
    def saved_share(self):
        return self.saved / self.characters if self.characters else 0.0

    @property
    def saved_word_share(self):
        """Keystrokes saved as a share of the characters inside words, the only
        part of the code that suggestions can write."""
        return self.saved / self.word_characters if self.word_characters else 0.0

    @property
    def accept_rate(self):
        return self.accepted / self.words if self.words else 0.0

    @property
    def first_share(self):
        return self.accepted_first / self.accepted if self.accepted else 0.0

    @property
    def mean_letters_before_accept(self):
        return self.letters_before_accept / self.accepted if self.accepted else 0.0


def pick_files(test_files, n=N_FILES, min_lines=LINES_PER_FILE, seed=SEED):
    """Pick n test files with at least min_lines lines, with a fixed seed."""
    eligible = [f for f in sorted(test_files) if read_source(f).count("\n") >= min_lines]
    return sorted(random.Random(seed).sample(eligible, n))


def first_lines(code, n=LINES_PER_FILE):
    return "".join(code.splitlines(keepends=True)[:n])


def simulate(code, suggester, stats=None):
    """Re-type code using suggester's suggestions; add the counts to stats."""
    stats = TypingStats() if stats is None else stats
    stats.characters += len(code)
    typed_up_to = 0
    for token in tokenize_code(code):
        if not token.is_word:
            continue
        word, start = token.text, token.offset
        stats.keystrokes += start - typed_up_to  # everything before the word, by hand
        stats.words += 1
        stats.word_characters += len(word)
        keys = len(word)                          # if no suggestion is accepted
        for letters in range(len(word) - 1):      # letters of the word typed so far
            _, suggestions = suggester.suggest(code[:start + letters])
            if word in suggestions:
                cost = suggestions.index(word) + 1  # Down presses, then Tab
                if letters + cost < len(word):
                    keys = letters + cost
                    stats.accepted += 1
                    stats.accepted_first += cost == 1
                    stats.letters_before_accept += letters
                    break
        stats.keystrokes += keys
        typed_up_to = start + len(word)
    stats.keystrokes += len(code) - typed_up_to
    return stats


def main():
    files = pick_files(load_split("test"))
    codes = [first_lines(read_source(f)) for f in files]
    print(f"Re-typing the first {LINES_PER_FILE} lines of {len(files)} test files "
          f"({sum(map(len, codes)):,} characters):")
    for f in files:
        print(f"  {f}")
    bases = {kind: train_base_model(kind) for kind in set(BASE_KIND.values())}

    rows = []
    for choice in CHOICES:
        suggester = Suggester(choice.kind, build_model(choice, bases[BASE_KIND[choice.kind]]),
                              k=SUGGESTIONS)
        start = time.perf_counter()
        stats = TypingStats()
        for code in codes:
            simulate(code, suggester, stats)
        rows.append({
            "model": choice.label,
            "characters": stats.characters,
            "keystrokes": stats.keystrokes,
            "keystrokes_saved": stats.saved,
            "saved_share": round(stats.saved_share, 4),
            "word_characters": stats.word_characters,
            "saved_word_share": round(stats.saved_word_share, 4),
            "words": stats.words,
            "accepted": stats.accepted,
            "accept_rate": round(stats.accept_rate, 4),
            "first_suggestion_share": round(stats.first_share, 4),
            "mean_letters_before_accept": round(stats.mean_letters_before_accept, 2),
        })
        print(f"{choice.label}: done in {time.perf_counter() - start:.0f}s")

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(SIMULATION_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'':28}{'keys saved, of':>22}")
    print(f"{'model':<28}{'all':>9}{'word chars':>13}{'words from list':>17}{'letters first':>15}")
    for r in rows:
        print(f"{r['model']:<28}{r['saved_share']:>9.1%}{r['saved_word_share']:>13.1%}"
              f"{r['accept_rate']:>17.1%}{r['mean_letters_before_accept']:>15.2f}")
    print(f"\nSaved {SIMULATION_CSV.relative_to(RESULTS_DIR.parent.parent).as_posix()}")


if __name__ == "__main__":
    main()
