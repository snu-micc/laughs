"""
LAUGHS Tokenizer
================
Splits a LAUGHS string into a list of tokens.

Examples:
  "benzene (at C2 phenyl via N1) hydroxy"
  → [NAME("benzene"), LPAREN, AT, LOCANT("C2"), NAME("phenyl"),
     VIA, LOCANT("N1"), RPAREN, NAME("hydroxy")]

  "ring {C1 C double C N C2}"
  → [RING, LBRACE, LOCANT("C1"), NAME("C"), DOUBLE, NAME("C"),
     NAME("N"), LOCANT("C2"), RBRACE]

  "methane chloro fourfold"
  → [NAME("methane"), NAME("chloro"), FOLD(4)]
"""

import re
from enum import Enum, auto
from dataclasses import dataclass
from typing import List

from ..common import ELEMENT_SYMBOLS


# Symbols that may anchor an `at` / `via` clause. Every element, plus `D` and
# `T` for the hydrogen isotopes — the encoder writes those for a `deuterium` /
# `tritium` port instead of a bare `H`. They stay out of ELEMENT_SYMBOLS, which
# is the periodic table proper; neither is any element's symbol (the ones
# beginning with those letters are all two characters), so nothing is shadowed.
_LOCANT_SYMBOLS = ELEMENT_SYMBOLS | {'D', 'T'}


class TokenType(Enum):
    NAME       = auto()   # benzene, phenyl, amide, methyl1, hydroxy, C, N, O, S ...
    LPAREN     = auto()   # (
    RPAREN     = auto()   # )
    LBRACE     = auto()   # {
    RBRACE     = auto()   # }
    AT         = auto()   # at
    VIA        = auto()   # via
    LOCANT     = auto()   # C1, N2, C3, ... (element + number)
    RANGE      = auto()   # - (only right after a locant)
    DOUBLE     = auto()   # double
    TRIPLE     = auto()   # triple
    FOLD       = auto()   # twofold..tenfold or x2..x10 (value: the integer)
    FUSED      = auto()   # fused
    BRIDGED    = auto()   # bridged
    SPIRO      = auto()   # spiro
    RING       = auto()   # ring
    SMILES_RAW = auto()   # contents of smiles{...}
    STEREO     = auto()   # _R / _S / _E / _Z (value: 'R'/'S'/'E'/'Z')
    CHARGE     = auto()   # charge+1/charge+2/charge-1/charge-2... (value: signed int)
    ISOTOPE    = auto()   # mass2/mass13/mass125... (value: int mass number)
    RADICAL    = auto()   # radical1/radical2/... (value: int # unpaired electrons)
    EOF        = auto()


@dataclass
class Token:
    type: TokenType
    value: str
    pos: int  # start offset in the input string

    def __repr__(self):
        if self.type in (TokenType.NAME, TokenType.LOCANT, 
                         TokenType.RANGE,
                         TokenType.SMILES_RAW):
            return f"{self.type.name}({self.value!r})"
        if self.type == TokenType.FOLD:
            return f"FOLD({self.value})"
        return self.type.name


# fold word → integer
_FOLD_WORDS = {
    "twofold": 2, "threefold": 3, "fourfold": 4, "fivefold": 5,
    "sixfold": 6, "sevenfold": 7, "eightfold": 8, "ninefold": 9,
    "tenfold": 10,
}

# keyword → token type (lowercase)
_KEYWORDS = {
    "at":      TokenType.AT,
    "via":     TokenType.VIA,
    "double":  TokenType.DOUBLE,
    "triple":  TokenType.TRIPLE,
    "fused":   TokenType.FUSED,
    "bridged": TokenType.BRIDGED,
    "spiro":   TokenType.SPIRO,
    "ring":    TokenType.RING,
}

# locant: element symbol + number (C1, N2, C10, ...)
_LOCANT_RE = re.compile(r'^([A-Z][a-z]?)(\d+)$')

# bond range separator, as in C2 - C3
_RANGE_RE = re.compile('-')

# xN fold: x2, x3, ...
_X_FOLD_RE = re.compile(r'^x(\d+)$')

# Stereo descriptor: _R, _S, _E, _Z (CIP designation, annotates the
# immediately preceding atom / bond / fragment token). Lowercase _r and
# _s are pseudo-asymmetric CIP codes used for meso / symmetric polycycle
# centres (1,3-disubstituted cyclobutane cis/trans, 1-adamantyl bridges
# etc.) where the CIP rules apply the auxiliary "R > S" tie-breaker
# because two ligands are enantiomeric — the modern CIP labeller emits
# these as lowercase r/s.
_STEREO_RE = re.compile(r'^_([RSEZrs])$')

# Charge descriptor: charge+1 / charge-2 / … — sign and magnitude are always
# explicit. Annotates the immediately preceding atom / locant token. Placed
# BEFORE stereo when both apply.
_CHARGE_RE = re.compile(r'^charge([+-])(\d+)$')

# Isotope descriptor: mass2/mass13/mass125... — annotates the immediately
# preceding atom / locant token with a mass number. Placed BEFORE charge
# (full ordering: atom → mass<N> → charge<±N> → radical<N> → _R/_S/_E/_Z).
# Bare D/T atoms use the `deuterium`/`tritium` fragment names instead.
_ISOTOPE_RE = re.compile(r'^mass(\d+)$')

# Radical descriptor: radical1/radical2/... — annotates the immediately
# preceding atom / locant token with the number of unpaired electrons.
# Magnitude is always explicit (radical1, not bare radical). Placed
# between charge and stereo: atom → mass<N> → charge<±N> → radical<N>
# → _R/_S/_E/_Z.
_RADICAL_RE = re.compile(r'^radical(\d+)$')

# Characters that make up a name / keyword
def _is_word_char(ch: str) -> bool:
    # '+' is a word char so `charge+1` lexes as ONE word. '-' already was,
    # which keeps `charge-1` whole too; the bare `-` of a bond range still
    # reads as RANGE because that check requires the word to BE '-'.
    return ch.isalnum() or ch in ('-', '_', '+')


class Tokenizer:
    """LAUGHS string → list of Tokens."""

    def __init__(self, text: str):
        self.text = text
        self.pos = 0
        self.length = len(text)
        self._inside_braces = False  # whether we are inside a {} block

    def tokenize(self) -> List[Token]:
        tokens: List[Token] = []
        while self.pos < self.length:
            ch = self.text[self.pos]

            # skip whitespace
            if ch.isspace():
                self.pos += 1
                continue

            # parentheses
            if ch == '(':
                tokens.append(Token(TokenType.LPAREN, '(', self.pos))
                self.pos += 1
                continue
            if ch == ')':
                tokens.append(Token(TokenType.RPAREN, ')', self.pos))
                self.pos += 1
                continue

            # braces
            if ch == '{':
                tokens.append(Token(TokenType.LBRACE, '{', self.pos))
                self.pos += 1
                self._inside_braces = True
                continue
            if ch == '}':
                tokens.append(Token(TokenType.RBRACE, '}', self.pos))
                self.pos += 1
                self._inside_braces = False
                continue

            # smiles{...} or smiles {...} is read as one raw token
            if self.text[self.pos:].startswith('smiles'):
                peek = self.pos + 6
                while peek < self.length and self.text[peek].isspace():
                    peek += 1
                if peek < self.length and self.text[peek] == '{':
                    tokens.append(self._read_smiles_raw())
                    continue

            # a word (name, keyword, locant, ...)
            if _is_word_char(ch):
                token = self._read_word(tokens)
                tokens.append(token)
                continue

            # anything else: skip
            self.pos += 1

        tokens.append(Token(TokenType.EOF, '', self.pos))
        return tokens

    def _read_word(self, prev_tokens: List[Token]) -> Token:
        """Read a run of word characters and classify it into a token type."""
        start = self.pos
        while self.pos < self.length and _is_word_char(self.text[self.pos]):
            self.pos += 1
        word = self.text[start:self.pos]

        # keyword
        if word in _KEYWORDS:
            return Token(_KEYWORDS[word], word, start)

        # stereo descriptor (_R, _S, _E, _Z) — annotates preceding token
        sm = _STEREO_RE.match(word)
        if sm:
            return Token(TokenType.STEREO, sm.group(1), start)

        # charge descriptor (charge+1, charge-2, ...) — annotates preceding
        # atom / locant. Signed int value.
        cm = _CHARGE_RE.match(word)
        if cm:
            sign = 1 if cm.group(1) == '+' else -1
            return Token(TokenType.CHARGE, str(sign * int(cm.group(2))), start)

        # isotope descriptor (mass2, mass13, mass125, ...) — annotates
        # preceding atom / locant. Stored as positive int mass number.
        im = _ISOTOPE_RE.match(word)
        if im:
            return Token(TokenType.ISOTOPE, im.group(1), start)

        # radical descriptor (radical1, radical2, ...) — annotates
        # preceding atom / locant. Stored as positive int (# unpaired
        # electrons).
        rm = _RADICAL_RE.match(word)
        if rm:
            return Token(TokenType.RADICAL, rm.group(1), start)

        # fold
        if word in _FOLD_WORDS:
            return Token(TokenType.FOLD, str(_FOLD_WORDS[word]), start)

        xm = _X_FOLD_RE.match(word)
        if xm:
            return Token(TokenType.FOLD, xm.group(1), start)

        # range (C2 "-" C3): only right after a locant
        brm = _RANGE_RE.match(word)
        if brm and prev_tokens and prev_tokens[-1].type == TokenType.LOCANT:
            return Token(TokenType.RANGE, word, start)

        # locant (C1, N2, ...)
        lm = _LOCANT_RE.match(word)
        if lm:
            # Inside {} an element + number is always a locant;
            # outside {} only after at / via / -.
            if self._inside_braces:
                return Token(TokenType.LOCANT, word, start)
            if prev_tokens and prev_tokens[-1].type in (TokenType.AT, TokenType.VIA, TokenType.RANGE):
                return Token(TokenType.LOCANT, word, start)
            # otherwise it is a name (e.g. methyl1, amino2)
            return Token(TokenType.NAME, word, start)

        # a bare element symbol after at/via (at C, at N, via O, ...) → LOCANT
        if word in _LOCANT_SYMBOLS and prev_tokens and prev_tokens[-1].type in (TokenType.AT, TokenType.VIA, TokenType.RANGE):
            return Token(TokenType.LOCANT, word, start)

        # anything else: NAME (benzene, phenyl, C, N, ...)
        return Token(TokenType.NAME, word, start)

    def _read_smiles_raw(self) -> Token:
        """Read the raw SMILES inside smiles{...} or smiles {...}."""
        start = self.pos
        self.pos += len('smiles')  # skip "smiles"
        # skip optional whitespace between 'smiles' and '{'
        while self.pos < self.length and self.text[self.pos].isspace():
            self.pos += 1
        self.pos += 1  # skip '{'
        # skip leading whitespace inside braces
        while self.pos < self.length and self.text[self.pos].isspace():
            self.pos += 1
        
        depth = 1
        content_start = self.pos
        while self.pos < self.length and depth > 0:
            if self.text[self.pos] == '{':
                depth += 1
            elif self.text[self.pos] == '}':
                depth -= 1
            if depth > 0:
                self.pos += 1
        
        content = self.text[content_start:self.pos].strip()
        self.pos += 1  # skip closing '}'
        return Token(TokenType.SMILES_RAW, content, start)


def tokenize(text: str) -> List[Token]:
    """Convenience wrapper: LAUGHS string → list of Tokens."""
    return Tokenizer(text).tokenize()
