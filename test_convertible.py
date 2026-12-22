"""Phase 1 tests: the code must match the Excel model to 1e-6."""

from dataclasses import replace

import numpy as np
import pytest

from convertible import (
    ConvertibleInputs,
    bond_floor,
    bs_option_per_share,
    build_stock_tree,
    european_convertible,
    price_convertible,
)

TOL = 1e-6


@pytest.fixture
def inp():
    return ConvertibleInputs()


# --- Excel targets --------------------------------------------------------- #
def test_excel_up_probability(inp):
    assert build_stock_tree(inp).p == pytest.approx(0.4736459765118995, abs=TOL)


def test_excel_default_probability(inp):
    assert inp.pd_step == pytest.approx(0.006666016214440185, abs=TOL)


def test_excel_convertible_value(inp):
    assert price_convertible(inp).price == pytest.approx(1666.532114623894, abs=TOL)


def test_excel_bond_floor(inp):
    assert bond_floor(inp) == pytest.approx(943.408143556348, abs=TOL)


def test_excel_conversion_value(inp):
    assert inp.parity == pytest.approx(1500.0, abs=TOL)


def test_excel_conversion_option(inp):
    option = price_convertible(inp).price - bond_floor(inp)
    assert option == pytest.approx(723.1239710675459, abs=TOL)


def test_excel_bs_call(inp):
    assert bs_option_per_share(inp) == pytest.approx(151.63874094282403, abs=TOL)


def test_excel_european_convertible(inp):
    assert european_convertible(inp) == pytest.approx(1701.601848270468, abs=TOL)


def test_excel_tree_minus_bs(inp):
    gap = price_convertible(inp).price - european_convertible(inp)
    assert gap == pytest.approx(-35.06973364657415, abs=TOL)


# --- Structure ------------------------------------------------------------- #
def test_no_conversion_equals_bond_floor(inp):
    """With nothing to convert into, the tree is just a straight bond."""
    no_conv = replace(inp, conversion_ratio=0.0)
    assert price_convertible(no_conv).price == pytest.approx(bond_floor(no_conv), abs=1e-9)


def test_decisions_agree_with_values(inp):
    """'Convert' nodes are worth exactly parity; 'Hold' nodes at least parity."""
    res = price_convertible(inp)
    assert [len(row) for row in res.decisions()] == [1, 2, 3, 4, 5, 6]
    for i in range(1, inp.steps + 1):
        parity = inp.conversion_ratio * res.tree.prices[i]
        conv = res.convert[i]
        np.testing.assert_allclose(res.values[i][conv], parity[conv])
        assert np.all(res.values[i][~conv] >= parity[~conv])


def test_non_annual_steps_rejected(inp):
    """Until Phase 2, a step count that would misplace coupons must fail loudly."""
    with pytest.raises(ValueError):
        price_convertible(replace(inp, steps=10))
