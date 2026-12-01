"""
autocomplete.py
The autocompletion engine: given a partial code string, run the Earley
parser on the completed tokens and analyse the last chart column.

Improvements over v1:
  - Prefix-aware filtering: if the last typed word is a partial identifier
    or keyword, suggestions are filtered to only those that start with it.
  - Symbol-table support: inject declared variable/function names so that
    "ID" slots return real identifiers rather than a generic placeholder.
  - Categorised suggestions: each suggestion carries a category tag
    (keyword, operator, identifier, literal, other) for rich UI display.
  - Graceful error handling: tokenizer errors are caught; partial prefixes
    are stripped before parsing so the engine never hard-crashes.
  - parse_time_ms reported for performance monitoring.
"""

import time
from grammar import Grammar, tokenize, KEYWORDS
from earley import EarleyParser, next_symbol, is_complete


# ── Suggestion categories ──────────────────────────────────────────────────
CATEGORY_KEYWORD    = "keyword"
CATEGORY_OPERATOR   = "operator"
CATEGORY_IDENTIFIER = "identifier"
CATEGORY_LITERAL    = "literal"
CATEGORY_OTHER      = "other"

KEYWORD_SET  = KEYWORDS
LITERAL_SET  = {"true", "false", "null", "NUM", "STR"}
OPERATOR_SET = {
    "+", "-", "*", "/", "%",
    "=", "==", "!=", "<", ">", "<=", ">=",
    "&&", "||", "!", "+=", "-=", "*=", "/=",
    "(", ")", "{", "}", ",", ";",
}


def _categorise(sym: str) -> str:
    if sym in KEYWORD_SET:
        return CATEGORY_KEYWORD
    if sym in LITERAL_SET:
        return CATEGORY_LITERAL
    if sym in OPERATOR_SET:
        return CATEGORY_OPERATOR
    if sym == "ID":
        return CATEGORY_IDENTIFIER
    return CATEGORY_OTHER


def _split_prefix(text: str):
    """
    Split 'text' into (completed_part, partial_word).

    The partial_word is the trailing sequence of alphanumeric/underscore
    characters that have NOT yet been tokenised to a complete token (i.e. the
    user is still typing).  The completed_part is everything before it.

    Examples:
        "x = whi"   -> ("x = ", "whi")
        "x = 5 + "  -> ("x = 5 + ", "")
        "foo("       -> ("foo(", "")
    """
    import re
    m = re.search(r"[A-Za-z_][A-Za-z0-9_]*$", text)
    if m:
        return text[: m.start()], m.group()
    return text, ""


class AutocompleteEngine:
    """
    High-level autocomplete engine that wraps the Earley parser.

    Args:
        grammar:      Grammar instance (defaults to the built-in extended grammar).
        symbol_table: Optional dict of {"variables": [...], "functions": [...]}
                      providing real identifier names to substitute for generic
                      "ID" suggestions.
    """

    def __init__(self, grammar=None, symbol_table=None):
        self.grammar      = grammar or Grammar()
        self.parser       = EarleyParser(self.grammar)
        self.symbol_table = symbol_table or {}

    def _identifier_candidates(self) -> list:
        """Gather all known identifiers from the symbol table."""
        candidates = []
        candidates.extend(self.grammar.all_keywords())
        candidates.extend(self.symbol_table.get("variables", []))
        candidates.extend(self.symbol_table.get("functions", []))
        return candidates

    def suggest(self, partial_text: str) -> dict:
        """
        Analyse partial_text and return autocomplete suggestions.

        Args:
            partial_text: Source code typed so far (possibly incomplete).

        Returns:
            A dict with keys:
                valid_prefix  (bool)   – True iff the parser has live states
                suggestions   (list)   – sorted list of suggestion dicts:
                                         {"symbol": str, "category": str,
                                          "display": str}
                chart_summary (list)   – per-column stats from EarleyParser
                token_count   (int)    – number of tokens successfully parsed
                parse_time_ms (float)  – wall-clock milliseconds for parsing
        """
        t0 = time.perf_counter()

        # 1. Split off any partial word at the end (not yet a complete token)
        completed_part, partial_word = _split_prefix(partial_text)

        # 2. Tokenize the completed portion (graceful – no crash on bad chars)
        try:
            raw_tokens = tokenize(completed_part, strict=False)
        except Exception:
            raw_tokens = []

        terminals = [sym for sym, _ in raw_tokens]

        # 3. Run the Earley parser
        chart = self.parser.parse(terminals)
        last_col = chart[len(terminals)]
        states   = list(last_col.values())

        # 4. Collect raw grammar-level suggestions (terminals awaited by states)
        raw_suggestions = set()
        for state in states:
            sym = next_symbol(state)
            if sym is not None and self.grammar.is_terminal(sym):
                raw_suggestions.add(sym)

        # 5. Expand generic "ID" into real identifiers from the symbol table
        expanded = set()
        for sym in raw_suggestions:
            if sym == "ID":
                # Replace "ID" with all known identifiers
                for name in self._identifier_candidates():
                    expanded.add(name)
                expanded.add("ID")   # keep the generic token for display
            else:
                expanded.add(sym)

        # 6. Filter by the partial word the user is currently typing
        if partial_word:
            pw_lower = partial_word.lower()
            filtered = {s for s in expanded if s.lower().startswith(pw_lower)}
            # If nothing matches (e.g. user typed a number prefix), fall back
            if not filtered:
                filtered = expanded
        else:
            filtered = expanded

        # 7. Build rich suggestion objects and sort by category then symbol
        cat_order = {
            CATEGORY_KEYWORD: 0, CATEGORY_IDENTIFIER: 1,
            CATEGORY_LITERAL: 2, CATEGORY_OPERATOR: 3, CATEGORY_OTHER: 4,
        }
        suggestion_list = []
        seen_display = set()
        for sym in filtered:
            cat = _categorise(sym)
            display = sym
            key = display
            if key in seen_display:
                continue
            seen_display.add(key)
            suggestion_list.append({
                "symbol":   sym,
                "category": cat,
                "display":  display,
            })

        suggestion_list.sort(key=lambda s: (cat_order.get(s["category"], 9), s["display"]))

        t1 = time.perf_counter()

        return {
            "valid_prefix":  len(states) > 0,
            "suggestions":   suggestion_list,
            "chart_summary": self.parser.chart_summary(chart),
            "token_count":   len(terminals),
            "parse_time_ms": round((t1 - t0) * 1000, 3),
            "partial_word":  partial_word,
        }

    def rank_candidates(self, partial_text: str, candidates: list) -> list:
        """
        Given a list of candidate strings (e.g. from an IDE symbol table),
        return only those that are grammatically valid at the current position.
        """
        result = self.suggest(partial_text)
        if not result["valid_prefix"]:
            return []
        cats = {s["category"] for s in result["suggestions"]}
        syms = {s["symbol"] for s in result["suggestions"]}

        if CATEGORY_IDENTIFIER in cats:
            return candidates   # any identifier is syntactically legal here
        return [c for c in candidates if c in syms]


# ── CLI demo ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    engine = AutocompleteEngine(
        symbol_table={
            "variables": ["counter", "total", "result", "index"],
            "functions": ["print", "sqrt", "max", "min"],
        }
    )

    demo_inputs = [
        "x",
        "x =",
        "x = 5 +",
        "if ( x",
        "if ( x == 5",
        "while ( counter <",
        "function add (",
        "for ( i = 0 ;",
        "return",
        "x = whi",       # partial keyword -> should suggest 'while'
    ]

    print("CFG Autocomplete Engine v3 — Demo\n" + "=" * 50)
    for text in demo_inputs:
        res = engine.suggest(text)
        syms = [s["display"] for s in res["suggestions"]]
        print(
            f"\nInput : {text!r}\n"
            f"Valid : {res['valid_prefix']}\n"
            f"Tokens: {res['token_count']}   "
            f"Parse : {res['parse_time_ms']} ms\n"
            f"Suggestions ({len(syms)}): {syms[:12]}"
            + (" ..." if len(syms) > 12 else "")
        )
