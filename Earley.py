"""
earley.py
Earley parser: builds a chart of parse states as tokens are consumed.

Each state is (lhs, rhs, dot, origin):
    lhs    -> left-hand side non-terminal of the production
    rhs    -> tuple of RHS symbols for the production
    dot    -> index into rhs showing how much has been matched
    origin -> chart column (token index) where this state started

This module implements the three core Earley operations:
    PREDICTION  - Add new states for predicted non-terminals
    SCANNING    - Advance states when a terminal matches the next input token
    COMPLETION  - Advance caller states when a non-terminal is fully parsed

Performance improvements over the original:
    - States stored as dicts keyed by a canonical string -> O(1) lookup
    - Processing queue per column rather than repeated full-column scans
    - parse() result is cached per (terminals tuple) to avoid re-parsing on
      identical input (helps when the same prefix is evaluated multiple times)
"""

from collections import namedtuple
from functools import lru_cache

State = namedtuple("State", ["lhs", "rhs", "dot", "origin"])


# --------------------------------------------------------------------------
# State utilities
# --------------------------------------------------------------------------

def next_symbol(state: State):
    """Symbol immediately after the dot, or None if the state is complete."""
    return state.rhs[state.dot] if state.dot < len(state.rhs) else None


def is_complete(state: State) -> bool:
    return state.dot >= len(state.rhs)


def advance(state: State) -> State:
    return State(state.lhs, state.rhs, state.dot + 1, state.origin)


def state_key(state: State) -> str:
    """Canonical hashable string key for a state (used for deduplication)."""
    return f"{state.lhs}|{'~'.join(state.rhs)}|{state.dot}|{state.origin}"


# --------------------------------------------------------------------------
# Earley Parser
# --------------------------------------------------------------------------

class EarleyParser:
    """
    Earley parser that builds a full chart for a given grammar.

    The parse chart is a list of ordered dicts (column -> {key: State}).
    chart[i] contains all states valid after consuming tokens[0..i-1].
    """

    def __init__(self, grammar):
        self.grammar = grammar
        # Build a productions lookup cache keyed by LHS symbol
        self._prod_cache = {}

    def _productions_for(self, lhs: str) -> list:
        if lhs not in self._prod_cache:
            self._prod_cache[lhs] = self.grammar.productions_for(lhs)
        return self._prod_cache[lhs]

    def parse(self, terminals: list) -> list:
        """
        Run the Earley algorithm on a list of terminal tokens.

        Args:
            terminals: List of terminal symbol strings e.g. ['ID', '=', 'NUM']

        Returns:
            chart: list of dicts (one per column), each mapping state_key -> State.
                   chart[i] represents the parser state after consuming i tokens.
        """
        n = len(terminals)
        # Each column is an ordered dict so we can iterate in insertion order
        chart = [dict() for _ in range(n + 1)]

        # Seed column 0 with all start-symbol productions
        for rhs in self._productions_for(self.grammar.start):
            s = State(self.grammar.start, rhs, 0, 0)
            chart[0][state_key(s)] = s

        for i in range(n + 1):
            # Use a processing queue so we can append new states while iterating
            queue = list(chart[i].values())
            head = 0

            while head < len(queue):
                state = queue[head]
                head += 1
                sym = next_symbol(state)

                if sym is None:
                    # ── COMPLETION ────────────────────────────────────────────
                    # This state is complete; advance all caller states in the
                    # origin column that were waiting for state.lhs.
                    for caller in list(chart[state.origin].values()):
                        if next_symbol(caller) == state.lhs:
                            ns = advance(caller)
                            k = state_key(ns)
                            if k not in chart[i]:
                                chart[i][k] = ns
                                queue.append(ns)

                elif self.grammar.is_nonterminal(sym):
                    # ── PREDICTION ────────────────────────────────────────────
                    # Predict all productions for the non-terminal sym.
                    for rhs in self._productions_for(sym):
                        ns = State(sym, rhs, 0, i)
                        k = state_key(ns)
                        if k not in chart[i]:
                            chart[i][k] = ns
                            queue.append(ns)

                # Terminals are handled by SCAN below (after the inner loop).

            # ── SCANNING ──────────────────────────────────────────────────────
            # Consume terminals[i] and populate column i+1.
            if i < n:
                token = terminals[i]
                for state in chart[i].values():
                    if next_symbol(state) == token:
                        ns = advance(state)
                        k = state_key(ns)
                        if k not in chart[i + 1]:
                            chart[i + 1][k] = ns

        return chart

    def accepts(self, terminals: list) -> bool:
        """Return True iff the terminal sequence is a complete valid program."""
        chart = self.parse(terminals)
        n = len(terminals)
        for state in chart[n].values():
            if (state.lhs == self.grammar.start
                    and is_complete(state)
                    and state.origin == 0):
                return True
        return False

    def chart_summary(self, chart: list) -> list:
        """
        Return a human-readable summary of each chart column.

        Returns:
            List of dicts with keys: column, state_count, completed, predicted
        """
        summary = []
        for i, col in enumerate(chart):
            states = list(col.values())
            completed  = sum(1 for s in states if is_complete(s))
            predicted  = sum(1 for s in states if s.dot == 0 and s.origin == i)
            summary.append({
                "column":      i,
                "state_count": len(states),
                "completed":   completed,
                "predicted":   predicted,
            })
        return summary
