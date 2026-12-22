"""
Convertible bond pricing on a binomial stock tree with issuer default risk.

Phase 1: a replica of a 5-step Excel model (NVIDIA convertible, annual steps).

Stock tree (Cox-Ross-Rubinstein):
  - u = exp(sigma * sqrt(dt)), d = 1 / u
  - p = (exp((r_c - q_c) * dt) - d) / (u - d)
  - Stock at step i, state j (j = number of up moves, j = 0 is the lowest price):
        S[i, j] = S0 * u^j * d^(i - j)

Default risk:
  - Intensity lambda = spread / (1 - R); per-step probability PD = 1 - exp(-lambda * dt)
  - If the issuer defaults during a step, the holder receives R * face at the end of it.

Bond pricing (backward induction), with DF = exp(-r_c * dt) and coupon C:
  - Maturity:   V = max(face + C, ratio * S)      (coupon is lost on conversion)
  - Continue:   cont = DF * [(1 - PD) * (p * V_up + (1 - p) * V_down) + PD * R * face]
  - Earlier:    V = max(C + cont, ratio * S)      (American conversion)
  - Today:      V = cont                          (no coupon, no conversion check)

Cross-check: if conversion is only allowed at maturity, the convertible is
approximated by the bond floor plus `ratio` Black-Scholes calls struck at
K = (face + C) / ratio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from black_scholes import bs_call


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ConvertibleInputs:
    """
    Defaults are the Excel inputs. Rates here are annually compounded; the
    properties below convert them to the continuous rates the model uses.
    """

    # Contract terms (given in the exam question)
    face: float = 1000.0
    coupon_rate: float = 0.04         # annual, paid once a year
    maturity: int = 5                 # years
    conversion_ratio: float = 5.0     # shares per bond

    # Market data (Bloomberg)
    spot: float = 300.0               # NVDA US Equity HP, 15-Oct-2026
    sigma: float = 0.35356            # OVDV, longest-dated ATM implied vol
    dividend_yield: float = 0.0046    # DVD, annual
    risk_free: float = 0.048933       # USGG5YR Index (5y UST), annual
    credit_spread: float = 0.004013   # YAS G-spread, NVDA 2% 06/15/2031

    # Assumptions
    recovery: float = 0.40            # market convention, not observed
    steps: int = 5                    # one step per year

    @property
    def coupon(self) -> float:
        return self.face * self.coupon_rate

    @property
    def dt(self) -> float:
        return self.maturity / self.steps

    @property
    def r_c(self) -> float:
        return math.log(1.0 + self.risk_free)

    @property
    def q_c(self) -> float:
        return math.log(1.0 + self.dividend_yield)

    @property
    def hazard(self) -> float:
        """Default intensity (lambda), per year."""
        return self.credit_spread / (1.0 - self.recovery)

    @property
    def pd_step(self) -> float:
        """Probability of default during one step, given survival so far."""
        return 1.0 - math.exp(-self.hazard * self.dt)

    @property
    def df_step(self) -> float:
        """Risk-free discount factor for one step."""
        return math.exp(-self.r_c * self.dt)

    @property
    def parity(self) -> float:
        """Conversion value today."""
        return self.conversion_ratio * self.spot


# --------------------------------------------------------------------------- #
# Stock tree
# --------------------------------------------------------------------------- #
@dataclass
class StockTree:
    prices: list[np.ndarray]  # prices[i] has i + 1 nodes, lowest price first
    u: float
    d: float
    p: float                  # risk-neutral probability of an up move


def build_stock_tree(inp: ConvertibleInputs) -> StockTree:
    """Cox-Ross-Rubinstein stock tree."""
    u = math.exp(inp.sigma * math.sqrt(inp.dt))
    d = 1.0 / u
    p = (math.exp((inp.r_c - inp.q_c) * inp.dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(f"up probability {p:.4f} is outside (0, 1): use more steps or a higher vol")

    prices = []
    for i in range(inp.steps + 1):
        j = np.arange(i + 1)
        prices.append(inp.spot * u**j * d ** (i - j))
    return StockTree(prices=prices, u=u, d=d, p=p)


# --------------------------------------------------------------------------- #
# Convertible
# --------------------------------------------------------------------------- #
@dataclass
class ConvertibleResult:
    price: float
    tree: StockTree
    values: list[np.ndarray]   # convertible value at every node
    convert: list[np.ndarray]  # True where the holder converts

    def decisions(self) -> list[list[str]]:
        """'Convert' / 'Hold' at every node, in the same layout as the tree."""
        return [["Convert" if c else "Hold" for c in step] for step in self.convert]


def price_convertible(inp: ConvertibleInputs) -> ConvertibleResult:
    """Value the convertible by stepping back from maturity to today."""
    if inp.steps != inp.maturity:
        raise ValueError("Phase 1 supports annual steps only (steps must equal maturity)")

    tree = build_stock_tree(inp)
    n = inp.steps
    default_payoff = inp.pd_step * inp.recovery * inp.face

    # Maturity: redeem (face + last coupon) or convert
    redeem = inp.face + inp.coupon
    conversion = inp.conversion_ratio * tree.prices[n]
    V = np.maximum(redeem, conversion)
    values = [V]
    convert = [conversion > redeem]

    for i in range(n - 1, -1, -1):
        expected = tree.p * V[1:] + (1.0 - tree.p) * V[:-1]
        cont = inp.df_step * ((1.0 - inp.pd_step) * expected + default_payoff)
        if i > 0:
            hold = inp.coupon + cont
            conversion = inp.conversion_ratio * tree.prices[i]
            V = np.maximum(hold, conversion)
            convert.append(conversion > hold)
        else:
            V = cont  # today: no coupon, no conversion check
            convert.append(np.array([False]))
        values.append(V)

    # Lists were filled from maturity backwards; flip so index i = step i
    return ConvertibleResult(price=float(V[0]), tree=tree, values=values[::-1], convert=convert[::-1])


# --------------------------------------------------------------------------- #
# Bond floor and Black-Scholes cross-check
# --------------------------------------------------------------------------- #
def bond_floor(inp: ConvertibleInputs) -> float:
    """
    Straight bond with the same default model, from discounted expected cash flows.
    Works on annual coupon dates.
    """
    df = math.exp(-inp.r_c)
    pd = 1.0 - math.exp(-inp.hazard)
    t = np.arange(1, inp.maturity + 1)

    promised = np.full(inp.maturity, inp.coupon)
    promised[-1] += inp.face
    expected = (1.0 - pd) * promised + pd * inp.recovery * inp.face
    return float(np.sum(df**t * (1.0 - pd) ** (t - 1) * expected))


def bs_option_per_share(inp: ConvertibleInputs) -> float:
    """Black-Scholes call on one share, struck at the effective conversion strike."""
    strike = (inp.face + inp.coupon) / inp.conversion_ratio
    return bs_call(inp.spot, strike, inp.maturity, inp.r_c, inp.q_c, inp.sigma)


def european_convertible(inp: ConvertibleInputs) -> float:
    """Convertible with conversion at maturity only: bond floor + ratio * BS call."""
    return bond_floor(inp) + inp.conversion_ratio * bs_option_per_share(inp)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    inp = ConvertibleInputs()
    result = price_convertible(inp)
    floor = bond_floor(inp)
    european = european_convertible(inp)

    print("NVIDIA convertible: 5y, 4% annual coupon, 5 shares per $1,000 bond")
    print(f"  Up probability p:         {result.tree.p:12.6f}")
    print(f"  Default prob. per step:   {inp.pd_step:12.6f}")
    print(f"  Convertible (5 steps):    {result.price:12.4f}")
    print(f"  Bond floor:               {floor:12.4f}")
    print(f"  Conversion value today:   {inp.parity:12.4f}")
    print(f"  Conversion option:        {result.price - floor:12.4f}")
    print(f"  BS call per share:        {bs_option_per_share(inp):12.4f}")
    print(f"  European convertible:     {european:12.4f}")
    print(f"  Tree - BS:                {result.price - european:12.4f}")

    print("\nDecision at each node (highest stock price first)")
    for i, (S, V, dec) in enumerate(zip(result.tree.prices, result.values, result.decisions())):
        print(f"  Year {i}")
        for s, v, word in reversed(list(zip(S, V, dec))):
            print(f"    S = {s:9.2f}   V = {v:9.2f}   {word}")
