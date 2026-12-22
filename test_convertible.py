"""Tests: Phase 1 must match the Excel model to 1e-6; Phase 2 checks the N-step engine."""

from dataclasses import replace

import numpy as np
import pytest

from convertible import (
    ConvertibleInputs,
    bond_floor,
    bs_option_per_share,
    build_stock_tree,
    early_exercise_premium,
    european_convertible,
    european_convertible_default_adjusted,
    gap_breakdown,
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


def test_excel_decisions(inp):
    """Convert/Hold at every node, lowest price first; checked against the Excel cells."""
    H, C = "Hold", "Convert"
    assert price_convertible(inp).decisions() == [
        [H],
        [H, H],
        [H, H, H],
        [H, H, H, C],
        [H, H, H, H, C],
        [H, H, C, C, C, C],
    ]


# --- N-step engine --------------------------------------------------------- #
@pytest.mark.parametrize("steps", [0, 4, 7, 12])
def test_steps_that_miss_coupon_dates_rejected(inp, steps):
    with pytest.raises(ValueError):
        price_convertible(replace(inp, steps=steps))


@pytest.mark.parametrize("steps", [5, 10, 50, 250])
def test_no_conversion_equals_bond_floor_any_steps(inp, steps):
    """Coupons and recovery are timed the same way in the tree and in the floor."""
    no_conv = replace(inp, conversion_ratio=0.0, steps=steps)
    assert price_convertible(no_conv).price == pytest.approx(bond_floor(no_conv), abs=1e-8)


def test_coupons_do_not_depend_on_steps(inp):
    """With no default risk the floor is five annual coupons plus face, for any N."""
    riskless = replace(inp, credit_spread=0.0)
    by_hand = sum(40 / 1.048933**t for t in range(1, 6)) + 1000 / 1.048933**5
    for steps in (5, 50, 500):
        assert bond_floor(replace(riskless, steps=steps)) == pytest.approx(by_hand, abs=1e-8)


def test_european_tree_converges_to_default_adjusted_bs(inp):
    """Tolerance $0.10: the remaining binomial error at N = 1000 is a few cents."""
    fine = replace(inp, steps=1000)
    tree = price_convertible(fine, american=False).price
    assert tree == pytest.approx(european_convertible_default_adjusted(fine), abs=0.10)
    assert abs(tree - european_convertible(fine)) > 20  # the unadjusted formula is not the limit


def test_value_has_converged(inp):
    """Tolerance $0.10: values wobble by a few cents as nodes shift around the strike."""
    v500, v1000 = (price_convertible(replace(inp, steps=n)).price for n in (500, 1000))
    assert v500 == pytest.approx(v1000, abs=0.10)


def test_gap_breakdown_sums_to_total(inp):
    gap = gap_breakdown(inp)
    assert gap["default"] + gap["steps"] + gap["early"] == pytest.approx(gap["total"], abs=1e-9)
    assert gap["total"] == pytest.approx(-35.06973364657415, abs=TOL)


def test_early_exercise_premium_rises_with_dividend(inp):
    premiums = [
        early_exercise_premium(replace(inp, steps=500, dividend_yield=q))
        for q in (0.0, 0.01, 0.02, 0.04, 0.06)
    ]
    assert premiums[0] >= 0
    assert all(b > a for a, b in zip(premiums, premiums[1:]))
