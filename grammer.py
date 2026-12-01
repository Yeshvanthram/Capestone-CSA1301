"""
grammar.py
Defines the Context-Free Grammar (CFG) used by the autocompletion engine
and a robust tokenizer that turns source text into a terminal token stream.

Grammar v3 — Extended C-like Language:

    PROGRAM   -> STMTS
    STMTS     -> STMT STMTS | STMT

    STMT      -> ASSIGN | IF | WHILE | FOR | RETURN | BREAK | CONTINUE | EXPR | FUNCDEF

    ASSIGN    -> ID = EXPR
               | ID += EXPR | ID -= EXPR | ID *= EXPR | ID /= EXPR

    IF        -> if ( COND ) { STMTS }
               | if ( COND ) { STMTS } else { STMTS }
               | if ( COND ) { STMTS } else IF

    WHILE     -> while ( COND ) { STMTS }

    FOR       -> for ( ASSIGN ; COND ; ASSIGN ) { STMTS }

    RETURN    -> return EXPR | return
    BREAK     -> break
    CONTINUE  -> continue

    FUNCDEF   -> function ID ( ) { STMTS }
               | function ID ( PARAMS ) { STMTS }
    PARAMS    -> PARAMS , ID | ID

    COND      -> COND || AND | AND
    AND       -> AND && REL  | REL
    NOT       -> ! NOT | REL
    REL       -> EXPR == EXPR | EXPR != EXPR | EXPR < EXPR
               | EXPR > EXPR  | EXPR <= EXPR | EXPR >= EXPR
               | EXPR

    EXPR      -> EXPR + TERM | EXPR - TERM | TERM
    TERM      -> TERM * FACTOR | TERM / FACTOR | TERM % FACTOR | FACTOR
    FACTOR    -> ( EXPR ) | ID | NUM | STR | true | false | null
               | - FACTOR | ! FACTOR | CALL

    CALL      -> ID ( )  | ID ( ARGLIST )
    ARGLIST   -> ARGLIST , EXPR | EXPR
"""

import re
from collections import defaultdict

# ---- Grammar rules -------------------------------------------------------
# Convention: UPPERCASE = non-terminal, everything else = terminal.
GRAMMAR_RULES = [
    # Program / multi-statement
    ("PROGRAM", ("STMTS",)),
    ("STMTS",   ("STMT", "STMTS")),
    ("STMTS",   ("STMT",)),

    # Statement types
    ("STMT", ("ASSIGN",)),
    ("STMT", ("COMPOUNDASSIGN",)),
    ("STMT", ("IF",)),
    ("STMT", ("WHILE",)),
    ("STMT", ("FOR",)),
    ("STMT", ("RETURN",)),
    ("STMT", ("BREAK",)),
    ("STMT", ("CONTINUE",)),
    ("STMT", ("FUNCDEF",)),
    ("STMT", ("EXPR",)),

    # Assignment
    ("ASSIGN", ("ID", "=", "EXPR")),

    # Compound assignment operators
    ("COMPOUNDASSIGN", ("ID", "+=", "EXPR")),
    ("COMPOUNDASSIGN", ("ID", "-=", "EXPR")),
    ("COMPOUNDASSIGN", ("ID", "*=", "EXPR")),
    ("COMPOUNDASSIGN", ("ID", "/=", "EXPR")),

    # If / else chains
    ("IF", ("if", "(", "COND", ")", "{", "STMTS", "}")),
    ("IF", ("if", "(", "COND", ")", "{", "STMTS", "}", "else", "{", "STMTS", "}")),
    ("IF", ("if", "(", "COND", ")", "{", "STMTS", "}", "else", "IF")),

    # While loop
    ("WHILE", ("while", "(", "COND", ")", "{", "STMTS", "}")),

    # For loop
    ("FOR", ("for", "(", "FORINIT", ";", "COND", ";", "FORUPDATE", ")", "{", "STMTS", "}")),
    ("FORINIT",   ("ASSIGN",)),
    ("FORINIT",   ("COMPOUNDASSIGN",)),
    ("FORUPDATE", ("ASSIGN",)),
    ("FORUPDATE", ("COMPOUNDASSIGN",)),

    # Return / break / continue
    ("RETURN",   ("return", "EXPR")),
    ("RETURN",   ("return",)),
    ("BREAK",    ("break",)),
    ("CONTINUE", ("continue",)),

    # Function definition
    ("FUNCDEF", ("function", "ID", "(", ")", "{", "STMTS", "}")),
    ("FUNCDEF", ("function", "ID", "(", "PARAMS", ")", "{", "STMTS", "}")),
    ("PARAMS",  ("PARAMS", ",", "ID")),
    ("PARAMS",  ("ID",)),

    # Conditions (with short-circuit operators)
    ("COND", ("COND", "||", "AND")),
    ("COND", ("AND",)),
    ("AND",  ("AND", "&&", "REL")),
    ("AND",  ("REL",)),
    ("REL",  ("EXPR", "==", "EXPR")),
    ("REL",  ("EXPR", "!=", "EXPR")),
    ("REL",  ("EXPR", "<",  "EXPR")),
    ("REL",  ("EXPR", ">",  "EXPR")),
    ("REL",  ("EXPR", "<=", "EXPR")),
    ("REL",  ("EXPR", ">=", "EXPR")),
    ("REL",  ("EXPR",)),

    # Arithmetic expressions (operator precedence encoded in grammar)
    ("EXPR",   ("EXPR", "+", "TERM")),
    ("EXPR",   ("EXPR", "-", "TERM")),
    ("EXPR",   ("TERM",)),
    ("TERM",   ("TERM", "*", "FACTOR")),
    ("TERM",   ("TERM", "/", "FACTOR")),
    ("TERM",   ("TERM", "%", "FACTOR")),
    ("TERM",   ("FACTOR",)),
    ("FACTOR", ("(", "EXPR", ")")),
    ("FACTOR", ("ID",)),
    ("FACTOR", ("NUM",)),
    ("FACTOR", ("STR",)),
    ("FACTOR", ("true",)),
    ("FACTOR", ("false",)),
    ("FACTOR", ("null",)),
    ("FACTOR", ("-", "FACTOR")),
    ("FACTOR", ("!", "FACTOR")),
    ("FACTOR", ("CALL",)),

    # Function calls
    ("CALL",    ("ID", "(", ")")),
    ("CALL",    ("ID", "(", "ARGLIST", ")")),
    ("ARGLIST", ("ARGLIST", ",", "EXPR")),
    ("ARGLIST", ("EXPR",)),
]

START_SYMBOL = "PROGRAM"


class Grammar:
    """Represents the CFG with fast lookup by left-hand side symbol."""

    def __init__(self, rules=None, start=None):
        self.rules = rules if rules is not None else GRAMMAR_RULES
        self.start = start or START_SYMBOL
        self.rules_by_lhs = defaultdict(list)
        for lhs, rhs in self.rules:
            self.rules_by_lhs[lhs].append(rhs)
        self.nonterminals = set(self.rules_by_lhs.keys())
        # Precompute all terminals that ever appear in any rule RHS
        all_syms = {sym for _, rhs in self.rules for sym in rhs}
        self.terminals = all_syms - self.nonterminals

    def is_nonterminal(self, symbol: str) -> bool:
        return symbol in self.nonterminals

    def is_terminal(self, symbol: str) -> bool:
        return not self.is_nonterminal(symbol)

    def productions_for(self, lhs: str) -> list:
        return self.rules_by_lhs.get(lhs, [])

    def all_keywords(self) -> set:
        """Return all keywords defined as terminals in the grammar."""
        return {t for t in self.terminals if t.isalpha() and t.islower()}


# ---- Tokenizer -----------------------------------------------------------
TOKEN_SPEC = [
    ("COMMENT",  r"//[^\n]*"),                          # single-line comment
    ("STR",      r'"(?:[^"\\]|\\.)*"'),                  # double-quoted string
    ("NUM",      r"\d+(\.\d+)?"),                        # integer or float
    ("ID",       r"[A-Za-z_][A-Za-z0-9_]*"),             # identifier / keyword
    ("OP",       r"===|!==|==|!=|<=|>=|&&|\|\||"
                 r"\+=|-=|\*=|/=|"
                 r"[+\-*/%=(){}<>,;!]"),                 # operators & punctuation
    ("SKIP",     r"[ \t\r\n]+"),                         # whitespace (ignored)
    ("MISMATCH", r"."),                                  # any other char -> skip
]
TOKEN_RE = re.compile("|".join(f"(?P<{n}>{p})" for n, p in TOKEN_SPEC))

KEYWORDS = {
    "if", "else", "while", "for", "function",
    "return", "break", "continue",
    "true", "false", "null",
}


def tokenize(text: str, strict: bool = False) -> list:
    """
    Turn source text into a list of (terminal_symbol, raw_text) pairs.

    Args:
        text:   The source code string to tokenize.
        strict: If True, raises ValueError on unrecognised characters.
                If False (default), skips them gracefully (better for autocomplete).

    Returns:
        List of (terminal_symbol, raw_text) tuples.
    """
    tokens = []
    for m in TOKEN_RE.finditer(text):
        kind = m.lastgroup
        raw  = m.group()

        if kind in ("SKIP", "COMMENT"):
            continue
        if kind == "MISMATCH":
            if strict:
                raise ValueError(
                    f"Unexpected character {raw!r} at position {m.start()}"
                )
            continue   # graceful: just skip unknown chars

        if kind == "STR":
            tokens.append(("STR", raw))
        elif kind == "NUM":
            tokens.append(("NUM", raw))
        elif kind == "ID":
            if raw in KEYWORDS:
                tokens.append((raw, raw))   # keyword -> literal terminal
            else:
                tokens.append(("ID", raw))
        else:  # OP
            tokens.append((raw, raw))

    return tokens


def get_token_stream(text: str) -> list:
    """Helper: return just the terminal symbol list (without raw text)."""
    return [sym for sym, _ in tokenize(text)]
