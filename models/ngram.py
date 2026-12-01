"""Letter and word n-gram models for next-word prediction.

Both models count, in the training code, how often each symbol follows each
context of n-1 symbols, and predict the most common one:

    WordNGram    symbols are tokens from models/tokenize_code.py. It predicts the
                 next word from the previous n-1 tokens.
    LetterNGram  symbols are characters. It predicts the next word one letter at a
                 time from the previous n-1 characters, until the word ends.

Smoothing. Probabilities use Laplace (add-one) smoothing:

    P(s | context) = (count(context, s) + 1) / (count(context) + V)

where V is the number of distinct symbols seen in training. Adding one never
changes which symbol is most common in a context that was seen, but it gives
unseen symbols a small non-zero probability. A context that never appeared in
training gives every symbol the same probability, 1/V, so on its own the model
has nothing to choose between.

Back-off. With backoff=True, an unseen context is shortened by dropping its
oldest symbol until a seen one is found (the empty context, as in n = 1, is
always seen). With backoff=False, the model makes no prediction for an unseen
context.

Ties go to the symbol that is more common overall, then to alphabetical order.

Each file is padded with start symbols, so the first words of a file have a
full-length context too.
"""

import keyword
from collections import Counter

from models.tokenize_code import tokenize_code

MAX_N = 10
MAX_WORD_LENGTH = 50  # stops the letter model from spelling forever


class NGramCounts:
    """How often each symbol follows each context, for context lengths 0 to max_n - 1."""

    def __init__(self, sequences, max_n):
        """sequences: (padded sequence, target indices) pairs. Each sequence is a
        str or tuple that starts with max_n - 1 padding symbols; only the symbols
        at the target indices are counted as outcomes."""
        self.max_n = max_n
        self.tables = []  # tables[k][context] = {symbol: count}, for contexts of length k
        for k in range(max_n):
            grams = Counter()
            for seq, targets in sequences:
                grams.update(seq[i - k:i + 1] for i in targets)  # context + symbol
            table = {}
            for gram, count in grams.items():
                table.setdefault(gram[:-1], {})[gram[-1]] = count
            self.tables.append(table)
        self.overall = next(iter(self.tables[0].values()), {})  # the empty context
        self.vocab_size = len(self.overall)
        self._ranked = {}
        self._totals = {}

    def following(self, context):
        """Return {symbol: count} for a context seen in training, or None."""
        return self.tables[len(context)].get(context)

    def ranked(self, context):
        """Return the symbols seen after the context, most likely first."""
        if context not in self._ranked:
            counts = self.following(context) or {}
            self._ranked[context] = sorted(
                counts, key=lambda s: (-counts[s], -self.overall[s], s))
        return self._ranked[context]

    def total(self, context):
        """Return how many times the context was followed by a counted symbol."""
        if context not in self._totals:
            self._totals[context] = sum((self.following(context) or {}).values())
        return self._totals[context]

    def probability(self, context, symbol):
        """Return the Laplace-smoothed P(symbol | context)."""
        counts = self.following(context) or {}
        return (counts.get(symbol, 0) + 1) / (self.total(context) + self.vocab_size)


class _NGramModel:
    """What both models share: the n and back-off settings and the contexts to try."""

    PAD = None  # padding symbol, set by each model

    def __init__(self, counts, n, backoff=True):
        if not 1 <= n <= counts.max_n:
            raise ValueError(f"n must be between 1 and {counts.max_n}, not {n}")
        self.counts = counts
        self.n = n
        self.backoff = backoff

    def variant(self, n, backoff):
        """Return a model with other settings that shares these trained counts."""
        return type(self)(self.counts, n, backoff)

    def _context(self, history):
        """The last n-1 symbols of history, padded at the front if it is shorter."""
        k = self.n - 1
        if k == 0:
            return history[:0]
        tail = history[-k:]
        return self.PAD * (k - len(tail)) + tail

    def _contexts_to_try(self, history):
        """The full context first; with back-off, then each shorter one down to empty."""
        context = self._context(history)
        if not self.backoff:
            return [context]
        return [context[i:] for i in range(len(context) + 1)]

    def probability(self, history, symbol):
        """Laplace-smoothed probability of the next symbol, using the context the
        model would predict from (the longest seen one, with back-off)."""
        contexts = self._contexts_to_try(history)
        context = next((c for c in contexts if self.counts.following(c)), contexts[0])
        return self.counts.probability(context, symbol)


class WordNGram(_NGramModel):
    """Predicts the next word from the previous n-1 tokens."""

    PAD = ("<s>",)

    @classmethod
    def train(cls, codes, n, backoff=True, max_n=None):
        """Train on source code strings, counting contexts up to max_n - 1 tokens
        (default n - 1). Use a larger max_n to make variants with bigger n later."""
        max_n = max_n or n
        sequences = []
        for code in codes:
            tokens = tokenize_code(code)
            seq = cls.PAD * (max_n - 1) + tuple(t.text for t in tokens)
            targets = [i + max_n - 1 for i, t in enumerate(tokens) if t.is_word]
            sequences.append((seq, targets))
        return cls(NGramCounts(sequences, max_n), n, backoff)

    def suggest(self, tokens, k=5, partial=""):
        """Return up to k words that could come after the tokens, most likely first.

        tokens is the context, as from context_tokens(). Only words starting with
        partial are suggested. With back-off, shorter contexts fill in when the
        full one has fewer than k matching words.
        """
        history = tuple(tokens[-(self.counts.max_n - 1):]) if self.counts.max_n > 1 else ()
        suggestions = []
        for context in self._contexts_to_try(history):
            for word in self.counts.ranked(context):
                if word.startswith(partial) and word not in suggestions:
                    suggestions.append(word)
                    if len(suggestions) == k:
                        return suggestions
        return suggestions

    def predict(self, tokens):
        """Return the most likely next word, or None if the model has no prediction."""
        suggestions = self.suggest(tokens, k=1)
        return suggestions[0] if suggestions else None

    def scores(self, tokens, k=10, partial="", discount=0.4):
        """Return {word: score} for the top k words after the tokens (used by the AST model).

        A word's score is the share of times it followed the longest seen context
        in training. Words found only after backing off further score that share
        in the shorter context times discount for each extra step back. This is
        "stupid back-off" (Brants et al., 2007). Only words starting with partial
        are included.
        """
        history = tuple(tokens[-(self.counts.max_n - 1):]) if self.counts.max_n > 1 else ()
        scores = {}
        weight = None
        for context in self._contexts_to_try(history):
            counts = self.counts.following(context)
            if not counts:
                continue
            weight = 1.0 if weight is None else weight * discount
            total = self.counts.total(context)
            for word in self.counts.ranked(context):
                if len(scores) == k:
                    return scores
                if word.startswith(partial) and word not in scores:
                    scores[word] = weight * counts[word] / total
        return scores

    def name_share(self, tokens):
        """Return the share of words after the longest seen context that are
        names rather than keywords (used by the AST model)."""
        history = tuple(tokens[-(self.counts.max_n - 1):]) if self.counts.max_n > 1 else ()
        for context in self._contexts_to_try(history):
            counts = self.counts.following(context)
            if counts:
                names = sum(c for w, c in counts.items() if not keyword.iskeyword(w))
                return names / self.counts.total(context)
        return 1.0

    def probability(self, tokens, word):
        """Return the Laplace-smoothed probability that word comes after the tokens."""
        return super().probability(tuple(tokens), word)


def _starts_word(char):
    return char.isidentifier()  # a letter or underscore


def _continues_word(char):
    return ("_" + char).isidentifier()  # a letter, digit or underscore


class LetterNGram(_NGramModel):
    """Predicts the next word one character at a time from the previous n-1 characters."""

    PAD = "\x02"  # marks the start of a file

    @classmethod
    def train(cls, codes, n, backoff=True, max_n=None):
        """Train on source code strings, counting contexts up to max_n - 1
        characters (default n - 1)."""
        max_n = max_n or n
        pad = cls.PAD * (max_n - 1)
        sequences = [(pad + code, range(max_n - 1, max_n - 1 + len(code))) for code in codes]
        return cls(NGramCounts(sequences, max_n), n, backoff)

    def _next_chars(self, text, allowed):
        """Yield the characters that could come next and pass allowed(), most
        likely first: the full context's, then (with back-off) shorter ones'."""
        seen = set()
        for context in self._contexts_to_try(text):
            for char in self.counts.ranked(context):
                if allowed(char) and char not in seen:
                    seen.add(char)
                    yield char

    def _spell(self, text, word):
        """Extend word one most-likely character at a time until the model's next
        character is not part of a word (or it has no prediction)."""
        while len(word) < MAX_WORD_LENGTH:
            char = next(self._next_chars(text + word, lambda c: True), None)
            if char is None or not _continues_word(char):
                break
            word += char
        return word

    def suggest(self, text, k=3, partial=""):
        """Return up to k words that could come next: the k most likely next
        characters, each spelled out to a whole word.

        text is the code before the word, partial the part of the word already
        typed. Suggestions include the partial word. The next characters come
        only from the context the model predicts from (the longest seen one
        that has any), because branching on letters from shorter contexts
        spells out made-up words.
        """
        text = text[-(self.counts.max_n - 1):] if self.counts.max_n > 1 else ""
        allowed = _continues_word if partial else _starts_word
        firsts = []
        for context in self._contexts_to_try(text + partial):
            firsts = [c for c in self.counts.ranked(context) if allowed(c)]
            if firsts:
                break
        suggestions = []
        for char in firsts:
            word = self._spell(text, partial + char)
            if word not in suggestions:
                suggestions.append(word)
            if len(suggestions) == k:
                break
        return suggestions

    def predict(self, text):
        """Return the most likely word starting right after text, or None."""
        text = text[-(self.counts.max_n - 1):] if self.counts.max_n > 1 else ""
        first = next(self._next_chars(text, _starts_word), None)
        return None if first is None else self._spell(text, first)
