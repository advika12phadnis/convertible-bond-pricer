"""Tests: Phase 1 must match the Excel model to 1e-6; Phase 2 checks the N-step engine."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from convertible import (
    ConvertibleInputs,
    accrued_interest,
    bond_floor,
    bs_option_per_share,
    build_stock_tree,
    early_exercise_premium,
    european_convertible,
    european_convertible_default_adjusted,
    gap_breakdown,
    price_convertible,
)
from vol_surface import VolSurface

TOL = 1e-6
SAMPLE_SURFACE = Path(__file__).parent / "data" / "sample_vol_surface.csv"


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


# --- 3a: volatility surface ------------------------------------------------ #
@pytest.fixture
def surface(inp):
    return VolSurface.from_csv(SAMPLE_SURFACE, spot=inp.spot)


@pytest.mark.parametrize("steps", [5, 100])
def test_flat_surface_reproduces_flat_vol(inp, steps):
    flat = VolSurface(inp.spot, [1, 3, 10], [0.6, 1.0, 1.4], np.full((3, 3), inp.sigma))
    base = replace(inp, steps=steps)
    assert price_convertible(replace(base, vol_surface=flat)).price == pytest.approx(
        price_convertible(base).price, abs=1e-9
    )


def test_interpolation_hits_grid_points(surface):
    for i, T in enumerate(surface.expiries):
        for j, m in enumerate(surface.moneyness):
            assert surface.vol(m * surface.spot, T) == pytest.approx(surface.vols[i, j], abs=1e-12)


def test_between_strikes_is_linear_in_vol(surface):
    """5y row: halfway between 39.0% at 0.70 and 37.4% at 0.80."""
    assert surface.vol(0.75 * surface.spot, 5) == pytest.approx(0.382, abs=1e-12)


def test_between_expiries_is_linear_in_total_variance(surface):
    K = surface.spot
    w3, w4, w5 = (surface.vol(K, T) ** 2 * T for T in (3, 4, 5))
    assert w3 < w4 < w5
    assert w4 == pytest.approx((w3 + w5) / 2, abs=1e-12)


def test_extrapolation_is_flat(surface):
    s = surface.spot
    assert surface.vol(0.3 * s, 5) == pytest.approx(surface.vol(0.6 * s, 5))
    assert surface.vol(2.0 * s, 5) == pytest.approx(surface.vol(1.3 * s, 5))
    assert surface.vol(s, 0.01) == pytest.approx(surface.vol(s, 0.25))
    assert surface.vol(s, 30) == pytest.approx(surface.vol(s, 5))


def test_csv_accepts_percent_or_decimals(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("# note\nexpiry,0.8,1.0\n1,40,35\n2,38,34\n")
    percent = VolSurface.from_csv(path, spot=100)
    path.write_text("expiry,0.8,1.0\n1,0.40,0.35\n2,0.38,0.34\n")
    np.testing.assert_allclose(percent.vols, VolSurface.from_csv(path, spot=100).vols)


@pytest.mark.parametrize(
    "text",
    [
        "expiry,0.8,1.0\n1,40,0.35\n",  # mixed units
        "expiry,0.8,1.0\n1,40,\n",      # missing vol
        "expiry,80,100\n1,40,35\n",     # moneyness in percent
        "expiry,1.0,0.8\n1,35,40\n",    # strikes out of order
    ],
)
def test_bad_csv_rejected(tmp_path, text):
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(ValueError):
        VolSurface.from_csv(path, spot=100)


def test_sample_surface_is_labelled_illustrative():
    assert SAMPLE_SURFACE.read_text().startswith("# ILLUSTRATIVE - not market data")


def test_skew_raises_the_price(inp, surface):
    """The effective strike is below spot, where a skewed surface has a higher vol."""
    skewed = replace(inp, steps=500, vol_surface=surface)
    assert skewed.effective_strike == pytest.approx(208)
    assert skewed.vol > inp.sigma
    assert price_convertible(skewed).price > price_convertible(replace(inp, steps=500)).price


# --- 3b: issuer call ------------------------------------------------------- #
@pytest.mark.parametrize("steps", [5, 100])
@pytest.mark.parametrize("call_price", [1000, 1100, 1500])
@pytest.mark.parametrize("trigger", [None, 1.3])
def test_callable_worth_no_more_than_non_callable(inp, steps, call_price, trigger):
    base = replace(inp, steps=steps)
    callable_ = replace(base, call_price=call_price, call_trigger=trigger)
    assert price_convertible(callable_).price <= price_convertible(base).price + 1e-9


def test_unreachable_call_price_equals_non_callable(inp):
    far = price_convertible(replace(inp, call_price=1e9))
    assert far.price == price_convertible(inp).price
    assert not any(step.any() for step in far.called)


def test_later_call_start_gives_higher_value(inp):
    values = [
        price_convertible(replace(inp, steps=100, call_price=1100, call_start=t)).price
        for t in (1, 2, 3, 4)
    ]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_call_start_at_maturity_equals_non_callable(inp):
    """There is no call check at maturity, so a call that only starts then has no effect."""
    late = replace(inp, steps=100, call_price=1100, call_start=5)
    assert price_convertible(late).price == price_convertible(replace(inp, steps=100)).price


def test_soft_call_lies_between_hard_call_and_no_call(inp):
    base = replace(inp, steps=100)
    hard = replace(base, call_price=1100, call_start=3)
    soft = replace(hard, call_trigger=1.3)
    assert soft.call_trigger * soft.conversion_price == pytest.approx(260)
    prices = [price_convertible(x).price for x in (hard, soft, base)]
    assert prices[0] < prices[1] < prices[2]


def test_called_node_by_hand(inp):
    """Year 4 at S = 300: holding is worth 1,525.72, so the issuer calls and forces 5 x 300."""
    res = price_convertible(replace(inp, call_price=1100, call_start=3))
    assert res.values[4][2] == pytest.approx(1500)
    assert res.decisions()[4] == ["Hold", "Hold", "Called: convert", "Called: convert", "Convert"]


def test_accrued_interest(inp):
    """Quarterly steps: $10 builds up each quarter, and the full $40 is due on coupon dates."""
    quarterly = replace(inp, steps=20)
    assert [accrued_interest(quarterly, i) for i in range(6)] == [0, 10, 20, 30, 40, 10]


def test_called_for_cash_includes_accrued(inp):
    """Year 3 at S = 210.66: the shares are worth 1,053, so the holder takes 1,100 + 40."""
    res = price_convertible(replace(inp, call_price=1100, call_start=3))
    assert res.decisions()[3][1] == "Called: cash"
    assert res.values[3][1] == pytest.approx(1140)


def test_callable_straight_bond_is_capped(inp):
    """With no conversion right, a called holder receives cash, at most the call price plus the $100 coupon."""
    res = price_convertible(replace(inp, conversion_ratio=0.0, coupon_rate=0.10, call_price=1000))
    assert res.price < bond_floor(replace(inp, coupon_rate=0.10))
    assert all(np.all(v <= 1100) for v in res.values[1:-1])
    assert "Called: cash" in res.decisions()[4]


@pytest.mark.parametrize("bad", [{"call_price": -1}, {"call_start": -1}, {"call_trigger": 1.3}])
def test_bad_call_terms_rejected(inp, bad):
    with pytest.raises(ValueError):
        replace(inp, **bad)


# --- 3c: stock-dependent default ------------------------------------------- #
def test_beta_zero_gives_the_same_default_probability_everywhere(inp):
    """beta = 0 is the Phase 1 model, so the Excel targets above also cover it."""
    assert inp.default_beta == 0
    np.testing.assert_allclose(inp.pd_at(np.array([50.0, 300.0, 1500.0])), inp.pd_step, rtol=1e-12)
    assert price_convertible(replace(inp, default_beta=0.0)).price == pytest.approx(1666.532114623894, abs=TOL)


def test_beta_one_doubles_intensity_when_stock_halves(inp):
    pd = replace(inp, default_beta=1.0).pd_at(np.array([150.0, 300.0, 600.0]))
    np.testing.assert_allclose(-np.log(1 - pd), inp.hazard * np.array([2.0, 1.0, 0.5]))


@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
def test_beta_lowers_value_in_down_states(inp, beta):
    """Every node before maturity where the stock is below today's price loses value."""
    base = price_convertible(inp)
    risky = price_convertible(replace(inp, default_beta=beta))
    for i in range(1, inp.steps):
        down = base.tree.prices[i] < inp.spot - 1e-6
        assert np.all(risky.values[i][down] < base.values[i][down])


def test_beta_raises_value_in_up_states(inp):
    """After one up move default is less likely, so the bond is worth more there."""
    up = [price_convertible(replace(inp, default_beta=b)).values[1][1] for b in (0.0, 1.0)]
    assert up[1] > up[0]


def test_beta_lowers_bond_floor(inp):
    floors = [bond_floor(replace(inp, steps=100, default_beta=b)) for b in (0.0, 0.5, 1.0, 2.0)]
    assert all(b < a for a, b in zip(floors, floors[1:]))


def test_floor_formula_and_tree_floor_join_up(inp):
    """The tree-priced floor used for beta > 0 tends to the closed form as beta goes to 0."""
    assert bond_floor(replace(inp, default_beta=1e-10)) == pytest.approx(bond_floor(inp), abs=1e-6)


def test_beta_with_no_credit_spread_changes_nothing(inp):
    safe = replace(inp, credit_spread=0.0)
    assert price_convertible(replace(safe, default_beta=2.0)).price == price_convertible(safe).price


def test_beta_limits(inp):
    with pytest.raises(ValueError):
        replace(inp, default_beta=-0.5)
    with pytest.raises(ValueError):
        european_convertible_default_adjusted(replace(inp, default_beta=1.0))


# --- 3d: dilution ---------------------------------------------------------- #
def test_zero_dilution_reproduces_excel(inp):
    assert inp.dilution == 0
    assert price_convertible(replace(inp, dilution=0.0)).price == pytest.approx(1666.532114623894, abs=TOL)


@pytest.mark.parametrize("steps", [5, 100])
def test_more_dilution_gives_lower_value(inp, steps):
    values = [
        price_convertible(replace(inp, steps=steps, dilution=x)).price for x in (0.0, 0.01, 0.05, 0.10, 0.50)
    ]
    assert all(b < a for a, b in zip(values, values[1:]))


def test_dilution_by_hand(inp):
    """At 25% dilution five shares are worth four: 4 x 300 today, and the strike is 1,040 / 4."""
    diluted = replace(inp, dilution=0.25)
    assert diluted.parity == pytest.approx(1200)
    assert diluted.effective_strike == pytest.approx(260)
    four_shares = replace(inp, conversion_ratio=4.0)
    assert price_convertible(diluted).price == pytest.approx(price_convertible(four_shares).price, abs=1e-9)


def test_dilution_does_not_touch_the_straight_bond(inp):
    assert bond_floor(replace(inp, dilution=0.5)) == bond_floor(inp)
    huge = replace(inp, dilution=1e9)
    assert price_convertible(huge).price == pytest.approx(bond_floor(inp), abs=TOL)


def test_diluted_european_tree_converges_to_default_adjusted_bs(inp):
    fine = replace(inp, steps=1000, dilution=0.10)
    tree = price_convertible(fine, american=False).price
    assert tree == pytest.approx(european_convertible_default_adjusted(fine), abs=0.10)


def test_soft_call_trigger_is_not_diluted(inp):
    """The trigger compares the market share price with the contract's conversion price."""
    assert replace(inp, dilution=0.10).conversion_price == inp.conversion_price == 200


def test_negative_dilution_rejected(inp):
    with pytest.raises(ValueError):
        replace(inp, dilution=-0.1)


# --- All extensions together ----------------------------------------------- #
def test_all_extensions_together_stay_within_bounds(inp, surface):
    """Below the same bond without a call, and never below the diluted shares after today."""
    full = replace(inp, steps=100, vol_surface=surface, default_beta=1.0, dilution=0.05,
                   call_price=1100, call_start=3, call_trigger=1.3)
    res = price_convertible(full)
    no_call = replace(full, call_price=None, call_trigger=None)
    assert res.price < price_convertible(no_call).price
    for S, V in zip(res.tree.prices[1:], res.values[1:]):
        assert np.all(V >= full.diluted_ratio * S - 1e-9)


# --- Economic sanity checks ------------------------------------------------ #
def test_no_default_no_dividend_matches_black_scholes(inp):
    """
    With no default and no dividend, early conversion is never worthwhile, so the
    American tree should equal bond + ratio * BS call. Tolerance $0.10 (under 0.01% of
    the price): what is left is binomial error, which shrinks as N grows.
    """
    clean = replace(inp, credit_spread=0.0, dividend_yield=0.0, steps=1000)
    assert price_convertible(clean).price == pytest.approx(european_convertible(clean), abs=0.10)
    assert early_exercise_premium(clean) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("spot", [20, 100, 200, 300, 600, 1500])
def test_worth_at_least_floor_and_conversion_value(inp, spot):
    at_spot = replace(inp, spot=spot, steps=100)
    assert price_convertible(at_spot).price >= max(bond_floor(at_spot), at_spot.parity) - 1e-9


def test_deep_in_the_money_converts_today(inp):
    """At a very high share price the holder should convert now, as the Excel's first node allows."""
    res = price_convertible(replace(inp, spot=1500, steps=100))
    assert res.decisions()[0] == ["Convert"]
    assert res.price == pytest.approx(7500)


def test_higher_vol_gives_higher_value(inp):
    values = [price_convertible(replace(inp, steps=200, sigma=s)).price for s in (0.15, 0.25, 0.35, 0.45, 0.60)]
    assert all(b > a for a, b in zip(values, values[1:]))
