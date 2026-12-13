"""LCL Formula Interpreter: parse formula strings into Formula AST nodes.

Supports arbitrary LCL formulas beyond the 7 predefined presets.

Grammar:
    formula     → implication
    implication → disjunction ( '->' disjunction )*
    disjunction → conjunction ( ('|'|'∨'|'or') conjunction )*
    conjunction → unary ( ('&'|'∧'|'and') unary )*
    unary       → unary_prefix primary
    unary_prefix→ 'not'|'¬'|'!'|'G'|'F'|'E'|'X'|'X^'<n>  (stackable)
    primary     → atom | 'true' | 'false' | '(' formula ')'
    atom        → identifier
"""

import re
from typing import Tuple, Optional

from logic.formula import (
    Formula, TrueFormula, AtomFormula, NotFormula, AndFormula,
    NextFormula, EventuallyFormula, GloballyFormula,
    true_, atom, neg, and_, or_, next_, eventually, globally, next_power
)


class ParseError(Exception):
    """Raised when formula parsing fails."""
    pass


class Lexer:
    """Tokenizer for LCL formula strings."""

    # Token types
    TOKEN_TYPES = [
        ('XPOWER',  r'X\^(\d+)'),         # X^n
        ('ARROW',   r'->|→'),              # implication
        ('TRUE',    r'true\b'),
        ('FALSE',   r'false\b'),
        ('NOT',     r'not\b|[¬!]'),
        ('AND',     r'and\b|[&∧]'),
        ('OR',      r'or\b|[|∨]'),
        ('GLOBALLY',r'G\b'),
        ('EVENTUALLY', r'[EF]\b'),
        ('NEXT',    r'X\b'),
        ('LPAREN',  r'\('),
        ('RPAREN',  r'\)'),
        ('ATOM',    r'[a-zA-Z_][a-zA-Z0-9_]*'),
        ('WS',      r'\s+'),
    ]
    MASTER_RE = re.compile(
        '|'.join(f'(?P<{name}>{pattern})' for name, pattern in TOKEN_TYPES)
    )

    def __init__(self, text: str):
        self.text = text
        self.tokens = []
        self.pos = 0
        self._tokenize()

    def _tokenize(self):
        pos = 0
        while pos < len(self.text):
            m = self.MASTER_RE.match(self.text, pos)
            if m is None:
                # finditer used to skip unknown characters silently ('!l' parsed as 'l')
                raise ParseError(f"Unexpected character {self.text[pos]!r} at position {pos} "
                                 f"in formula: {self.text!r}")
            pos = m.end()
            kind = m.lastgroup
            if kind == 'WS':
                continue
            value = m.group()
            if kind == 'XPOWER':
                # value is e.g. 'X^3'; strip the 'X^' prefix to get the integer
                n = int(value[2:])
                self.tokens.append(('XPOWER', n))
            else:
                self.tokens.append((kind, value))
        self.tokens.append(('EOF', ''))

    def peek(self) -> Tuple[str, object]:
        return self.tokens[self.pos]

    def consume(self, expected_kind: str = None) -> Tuple[str, object]:
        tok = self.tokens[self.pos]
        if expected_kind and tok[0] != expected_kind:
            raise ParseError(
                f"Expected {expected_kind!r} but got {tok[0]!r} ({tok[1]!r}) "
                f"in formula: {self.text!r}"
            )
        self.pos += 1
        return tok

    def at_end(self) -> bool:
        return self.tokens[self.pos][0] == 'EOF'


class Parser:
    """Recursive-descent parser producing Formula AST nodes."""

    def __init__(self, text: str):
        self.lexer = Lexer(text)

    def parse(self) -> Formula:
        result = self._parse_implication()
        if not self.lexer.at_end():
            tok = self.lexer.peek()
            raise ParseError(f"Unexpected token {tok[1]!r} at end of formula")
        return result

    # ─── Grammar rules (descending precedence) ───

    def _parse_implication(self) -> Formula:
        """implication → disjunction ('->' disjunction)*"""
        left = self._parse_disjunction()
        while self.lexer.peek()[0] == 'ARROW':
            self.lexer.consume('ARROW')
            right = self._parse_disjunction()
            # A → B  ≡  ¬A ∨ B
            left = or_(neg(left), right)
        return left

    def _parse_disjunction(self) -> Formula:
        """disjunction → conjunction (('|'|'∨'|'or') conjunction)*"""
        left = self._parse_conjunction()
        while self.lexer.peek()[0] == 'OR':
            self.lexer.consume('OR')
            right = self._parse_conjunction()
            left = or_(left, right)
        return left

    def _parse_conjunction(self) -> Formula:
        """conjunction → unary (('&'|'∧'|'and') unary)*"""
        left = self._parse_unary()
        while self.lexer.peek()[0] == 'AND':
            self.lexer.consume('AND')
            right = self._parse_unary()
            left = and_(left, right)
        return left

    def _parse_unary(self) -> Formula:
        """unary → unary_prefix* primary  (prefix operators are right-associative)"""
        kind, val = self.lexer.peek()

        if kind == 'NOT':
            self.lexer.consume('NOT')
            return neg(self._parse_unary())

        if kind == 'GLOBALLY':
            self.lexer.consume('GLOBALLY')
            return globally(self._parse_unary())

        if kind == 'EVENTUALLY':
            self.lexer.consume('EVENTUALLY')
            return eventually(self._parse_unary())

        if kind == 'NEXT':
            self.lexer.consume('NEXT')
            return next_(self._parse_unary())

        if kind == 'XPOWER':
            self.lexer.consume('XPOWER')
            n = val  # already an int
            sub = self._parse_unary()
            return next_power(sub, n)

        return self._parse_primary()

    def _parse_primary(self) -> Formula:
        """primary → 'true' | 'false' | '(' formula ')' | atom"""
        kind, val = self.lexer.peek()

        if kind == 'TRUE':
            self.lexer.consume('TRUE')
            return true_()

        if kind == 'FALSE':
            self.lexer.consume('FALSE')
            # false ≡ ¬true
            return neg(true_())

        if kind == 'LPAREN':
            self.lexer.consume('LPAREN')
            inner = self._parse_implication()
            self.lexer.consume('RPAREN')
            return inner

        if kind == 'ATOM':
            self.lexer.consume('ATOM')
            return atom(val)

        raise ParseError(
            f"Unexpected token {kind!r} ({val!r}). "
            f"Expected: true, false, atom name, or '('"
        )


# ─── Public API ───

def parse_formula(text: str) -> Formula:
    """Parse a formula string into a Formula AST node.

    Args:
        text: formula string, e.g. "G(l_nz and not X not l_nz)"

    Returns:
        Formula AST node

    Raises:
        ParseError: if the formula is syntactically invalid

    Examples:
        >>> parse_formula("true")
        true
        >>> parse_formula("G l_nz")
        G(l_nz)
        >>> parse_formula("X^3 G(l_nz and not l_osc)")
        X(X(X(G((l_nz ∧ ¬(l_osc))))))
        >>> parse_formula("G F l_lro")
        G(E(l_lro))
        >>> parse_formula("l_nz -> l_bd")
        (¬(l_nz) ∨ l_bd)
    """
    return Parser(text).parse()


def formula_from_name(name: str, J: int = 1) -> Formula:
    """Get one of the 7 predefined preset formulas by name (Phi1..Phi7).

    Args:
        name: 'Phi1', 'Phi2', 'Phi3', 'Phi4', 'Phi5', 'Phi6', 'Phi7'
              Also accepts lowercase: 'phi1' .. 'phi7'
        J: starting threshold parameter

    Returns:
        Formula AST node

    Raises:
        ValueError: if name is unknown
    """
    from logic.formula import build_experiment_formulas
    name_upper = name[0].upper() + name[1:].lower().replace('phi', 'Phi')
    name_upper = name.upper().replace('PHI', 'Phi')

    formulas = build_experiment_formulas(J)
    if name_upper not in formulas:
        # Try case-insensitive
        for k in formulas:
            if k.lower() == name.lower():
                name_upper = k
                break
        else:
            raise ValueError(
                f"Unknown formula name {name!r}. "
                f"Available: {list(formulas.keys())} or custom formula strings."
            )
    phi = formulas[name_upper]
    if callable(phi):
        # Phi5 is parameterized; default to period k=2
        phi = phi(2)
    return phi


def resolve_formula(formula_arg: str, J: int = 1) -> Formula:
    """Resolve a formula from either a name (Phi1..Phi7) or a raw formula string.

    Args:
        formula_arg: 'Phi1'..'Phi7' OR a formula string like "G(l_nz and not l_osc)"
        J: starting threshold for predefined formulas

    Returns:
        Formula AST node
    """
    # Check if it looks like a predefined name
    if re.match(r'^[Pp][Hh][Ii][1-7]$', formula_arg.strip()):
        return formula_from_name(formula_arg, J)
    # Otherwise parse as formula string
    return parse_formula(formula_arg)


# ─── Pretty printer ───

def formula_to_str(phi: Formula) -> str:
    """Convert a Formula AST back to a readable string."""
    if isinstance(phi, TrueFormula):
        return "true"
    if isinstance(phi, AtomFormula):
        return phi.label
    if isinstance(phi, NotFormula):
        inner = formula_to_str(phi.sub)
        if isinstance(phi.sub, (AtomFormula, TrueFormula)):
            return f"¬{inner}"
        return f"¬({inner})"
    if isinstance(phi, AndFormula):
        l = formula_to_str(phi.left)
        r = formula_to_str(phi.right)
        return f"({l} ∧ {r})"
    if isinstance(phi, NextFormula):
        return f"X {formula_to_str(phi.sub)}"
    if isinstance(phi, EventuallyFormula):
        return f"F {formula_to_str(phi.sub)}"
    if isinstance(phi, GloballyFormula):
        return f"G {formula_to_str(phi.sub)}"
    return repr(phi)
