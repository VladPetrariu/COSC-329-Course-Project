"""Turn Python code into the token sequence the word n-gram model works with.

Python's built-in tokenize module splits the code, and each token becomes:

    identifiers and keywords   kept as they are: self, range, return, ...
    operators and brackets     kept as they are: . ( ) = : ...
    strings (incl. f-strings)  <STR>
    numbers                    <NUM>
    end of a logical line      <NEWLINE>
    indent / dedent            <INDENT> / <DEDENT>
    comments and blank lines   dropped

The "words" a model predicts are the identifier and keyword tokens (is_word).

Entry points:
    tokenize_code(code)      every token of a complete piece of code, with offsets
    context_tokens(prefix)   the tokens before the cursor, for cut-off code
    cursor_context(prefix)   the same, plus whether the cursor is in code (not in
                             a string or comment)
"""

import bisect
import io
import re
import tokenize
from dataclasses import dataclass

STRING = "<STR>"
NUMBER = "<NUM>"
NEWLINE = "<NEWLINE>"
INDENT = "<INDENT>"
DEDENT = "<DEDENT>"

_MARKERS = {
    tokenize.STRING: STRING,
    tokenize.NUMBER: NUMBER,
    tokenize.NEWLINE: NEWLINE,
    tokenize.INDENT: INDENT,
    tokenize.DEDENT: DEDENT,
}
_DROPPED = {tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER, tokenize.ENCODING}

# Since Python 3.12, f-strings (and t-strings in 3.14) come out as several tokens.
# They are collapsed into a single <STR>, the same as on older Pythons.
_STRING_STARTS = {
    getattr(tokenize, name) for name in ("FSTRING_START", "TSTRING_START")
    if hasattr(tokenize, name)
}
_STRING_ENDS = {
    getattr(tokenize, name) for name in ("FSTRING_END", "TSTRING_END")
    if hasattr(tokenize, name)
}

# Placeholder name put at the cursor of cut-off code (see context_tokens).
_CURSOR = "__cursor__"
# A word that starts right at a word boundary and runs to the end of the text.
_PARTIAL_WORD = re.compile(r"(?<!\w)[^\W\d]\w*\Z")
_ENDS_IN_WORD_CHAR = re.compile(r"\w\Z")


@dataclass(frozen=True)
class Token:
    text: str      # what the model sees: a name, an operator, or a marker like <STR>
    offset: int    # character offset in the code where the token starts
    is_word: bool  # True for identifiers and keywords, the tokens that get predicted


def _raw_tokens(code):
    """Yield tokenize's tokens, stopping quietly at the first error.

    Cut-off code often ends in an error (an unclosed bracket or string), but
    everything before the error is still tokenized correctly.
    """
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.ERRORTOKEN:
                return
            yield tok
    except (tokenize.TokenError, SyntaxError):
        return


def tokenize_code(code):
    """Return the model tokens of the code, in order, with character offsets."""
    line_starts = [0] + [m.end() for m in re.finditer("\n", code)]

    def offset_of(row, col):
        if row - 1 < len(line_starts):
            return line_starts[row - 1] + col
        return len(code)  # tokens tokenize adds after the last line

    tokens = []
    string_depth = 0  # > 0 while inside an f-string or t-string
    for tok in _raw_tokens(code):
        if tok.type in _STRING_STARTS:
            if string_depth == 0:
                tokens.append(Token(STRING, offset_of(*tok.start), False))
            string_depth += 1
        elif tok.type in _STRING_ENDS:
            string_depth -= 1
        elif string_depth or tok.type in _DROPPED:
            continue
        else:
            text = _MARKERS.get(tok.type, tok.string)
            tokens.append(Token(text, offset_of(*tok.start), tok.type == tokenize.NAME))
    return tokens


def context_tokens(prefix):
    """Return the token texts before the cursor, given all the code before it.

    The prefix is cut-off code: it can end mid-statement, inside open brackets,
    or on a fresh indented line. To get exactly the tokens the full file would
    give at this point, a placeholder name is put at the cursor, the code is
    tokenized, and everything from the placeholder on is dropped. That way an
    indented empty line still produces <INDENT> or <DEDENT>.

    The prefix should end where the next word starts. If the cursor may be in
    the middle of a word, call split_partial_word first.
    """
    return cursor_context(prefix)[0]


def cursor_context(prefix):
    """Return (tokens, in_code): context_tokens(prefix), plus whether the cursor
    is in code. in_code is False inside a string or a comment (or when the code
    before the cursor does not tokenize), where the editor should not suggest."""
    glue = " " if _ENDS_IN_WORD_CHAR.search(prefix) else ""  # keep the placeholder separate
    cursor_offset = len(prefix) + len(glue)
    tokens = tokenize_code(prefix + glue + _CURSOR)
    for i in range(len(tokens) - 1, -1, -1):
        if tokens[i].offset == cursor_offset and tokens[i].text == _CURSOR:
            return [t.text for t in tokens[:i]], True
    # The placeholder never became a token: the cursor is inside a string or a
    # comment, or the code before it does not tokenize. Keep what came before.
    return [t.text for t in tokens if t.offset < len(prefix)], False


def split_partial_word(text_before_cursor):
    """Split off the word being typed at the cursor.

    Returns (prefix, partial): "x = os.pa" -> ("x = os.", "pa"), and
    "x = os." -> ("x = os.", ""). The editor predicts from the prefix and
    filters suggestions by the partial word.
    """
    match = _PARTIAL_WORD.search(text_before_cursor)
    if not match:
        return text_before_cursor, ""
    return text_before_cursor[:match.start()], match.group()


def line_and_column(code, offset):
    """Return the 1-based line and 0-based column of a character offset."""
    line_starts = [0] + [m.end() for m in re.finditer("\n", code)]
    line = bisect.bisect_right(line_starts, offset)
    return line, offset - line_starts[line - 1]
