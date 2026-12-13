import pytest

from logic.interpreter import ParseError, formula_to_str, parse_formula, resolve_formula


def test_bang_is_negation():
    assert formula_to_str(parse_formula("G(!l_nz)")) == formula_to_str(parse_formula("G(not l_nz)"))
    assert formula_to_str(parse_formula("!l_nz")) != formula_to_str(parse_formula("l_nz"))


@pytest.mark.parametrize("text", ["~l_nz", "G(l_nz # l_bd)"])
def test_unknown_character_is_rejected(text):
    with pytest.raises(ParseError):
        parse_formula(text)


@pytest.mark.parametrize("text", [f"Phi{i}" for i in range(1, 8)]
                         + ["G(l_nz and not l_osc)", "F G l_lro", "X^3 G(l_nz -> l_bd)"])
def test_documented_formulas_parse(text):
    resolve_formula(text)
