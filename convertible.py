"""
Convertible bond pricing on a binomial stock tree with issuer default risk.

With the default 5 annual steps this replicates an Excel model of an NVIDIA
convertible. With more steps (dt = T / N) it converges to the continuous-time value.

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
                C is added only on annual coupon dates, whatever the step size
  - Today:      V = max(cont, ratio * S)          (no coupon)

Volatility:
  - Default: one flat vol (sigma) for the whole tree
  - With a vol_surface: the implied vol at the conversion option's own strike and
    expiry, surface.vol(K, T). It is still one vol for the whole tree.

Stock-dependent default (off by default, beta = 0):
  - lambda(S) = lambda_0 * (S / S0)^(-beta), with lambda_0 from the spread as above
  - Each node uses its own PD for the step that starts there, so default becomes more
    likely after the stock falls and less likely after it rises

Dilution (off by default):
  - Conversion creates new shares, so each share received is worth S / (1 + dilution),
    where dilution = new shares / existing shares if every bond converts
  - Wherever the model compares or pays ratio * S, it uses ratio * S / (1 + dilution)

Issuer call (off by default):
  - A called holder is paid cash = call_price + accrued interest, or converts and
    gets the shares only. Accrued interest is the coupon earned since the last coupon
    date, and the full coupon C on a coupon date.
  - From call_start on, the issuer calls at any node where Hold > cash, where
    Hold = cont (+ C on a coupon date). The holder then takes max(cash, ratio * S).
  - Soft call: with a call_trigger, the issuer may only call where
    S >= call_trigger * conversion price, and conversion price = face / ratio.
  - There is no call check today (time 0) or at maturity.

Cross-checks, if conversion is only allowed at maturity (strike K = (face + C) / ratio):
  - Excel version:     bond floor + ratio * BS call
  - Default-adjusted:  bond floor + ratio * exp(-lambda * T) * BS call
The tree pays the share payoff only if the issuer survives, so its European value
converges to the second formula, not the first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from black_scholes import bs_call
from vol_surface import VolSurface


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

    # Market data (Bloomberg, all as of 15-Oct-2026)
    spot: float = 300.0               # NVDA US Equity HP
    sigma: float = 0.35356            # OVDV, longest-dated ATM implied vol
    dividend_yield: float = 0.0046    # DVD, annual
    risk_free: float = 0.048933       # USGG5YR Index (5y UST), annual
    credit_spread: float = 0.004013   # YAS G-spread, NVDA 2% 06/15/2031

    # Assumptions
    recovery: float = 0.40            # market convention, not observed
    steps: int = 5                    # tree steps; a multiple of maturity

    # Extensions (off by default, which gives the Excel model)
    vol_surface: VolSurface | None = None  # if set, replaces the flat sigma
    call_price: float | None = None        # before accrued interest; None = not callable
    call_start: float = 0.0                # years until the issuer may call
    call_trigger: float | None = None      # soft call, e.g. 1.30 = 130% of conversion price

    default_beta: float = 0.0              # how fast default risk rises as the stock falls
    dilution: float = 0.0                  # new shares / existing shares if all bonds convert

    def __post_init__(self) -> None:
        if self.default_beta < 0:
            raise ValueError("default_beta cannot be negative")
        if self.dilution < 0:
            raise ValueError("dilution cannot be negative")
        if self.call_price is not None and self.call_price <= 0:
            raise ValueError("call_price must be positive")
        if self.call_start < 0:
            raise ValueError("call_start cannot be negative")
        if self.call_trigger is not None:
            if self.call_price is None:
                raise ValueError("call_trigger needs a call_price")
            if self.call_trigger <= 0 or self.conversion_ratio <= 0:
                raise ValueError("a soft call needs a positive trigger and conversion ratio")

    @property
    def coupon(self) -> float:
        return self.face * self.coupon_rate

    @property
    def dt(self) -> float:
        return self.maturity / self.steps

    @property
    def steps_per_year(self) -> int:
        """Whole number of steps between coupons, so every coupon lands on a node."""
        if self.steps < self.maturity or self.steps % self.maturity != 0:
            raise ValueError(f"steps must be a positive multiple of maturity ({self.maturity})")
        return self.steps // self.maturity

    @property
    def r_c(self) -> float:
        return math.log(1.0 + self.risk_free)

    @property
    def q_c(self) -> float:
        return math.log(1.0 + self.dividend_yield)

    @property
    def hazard(self) -> float:
        """Default intensity (lambda_0), per year, at today's stock price."""
        return self.credit_spread / (1.0 - self.recovery)

    @property
    def pd_step(self) -> float:
        """Probability of default during one step, given survival so far (beta = 0)."""
        return 1.0 - math.exp(-self.hazard * self.dt)

    def pd_at(self, stock: np.ndarray) -> np.ndarray:
        """Default probability for the step starting at each stock price."""
        hazard = self.hazard * (stock / self.spot) ** (-self.default_beta)
        return 1.0 - np.exp(-hazard * self.dt)

    @property
    def df_step(self) -> float:
        """Risk-free discount factor for one step."""
        return math.exp(-self.r_c * self.dt)

    @property
    def diluted_ratio(self) -> float:
        """Shares per bond after dilution, measured in today's undiluted shares."""
        return self.conversion_ratio / (1.0 + self.dilution)

    @property
    def effective_strike(self) -> float:
        """Share price at which converting at maturity beats redemption."""
        if self.conversion_ratio <= 0:
            raise ValueError("there is no conversion strike when the conversion ratio is 0")
        return (self.face + self.coupon) / self.diluted_ratio

    @property
    def conversion_price(self) -> float:
        """Face value given up per share received: a contract term, so not diluted."""
        if self.conversion_ratio <= 0:
            raise ValueError("there is no conversion price when the conversion ratio is 0")
        return self.face / self.conversion_ratio

    @property
    def vol(self) -> float:
        """Vol the model uses: flat sigma, or the surface vol at the effective strike."""
        if self.vol_surface is None or self.conversion_ratio == 0:
            return self.sigma
        return self.vol_surface.vol(self.effective_strike, self.maturity)

    @property
    def parity(self) -> float:
        """Conversion value today."""
        return self.diluted_ratio * self.spot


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
    u = math.exp(inp.vol * math.sqrt(inp.dt))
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
    convert: list[np.ndarray]  # True where the holder ends up with shares
    called: list[np.ndarray]   # True where the issuer calls

    def decisions(self) -> list[list[str]]:
        """
        What happens at every node, in the same layout as the tree:
        'Hold', 'Convert' (holder's choice), 'Called: convert' or 'Called: cash'.
        """
        names = {
            (False, False): "Hold",
            (True, False): "Convert",
            (True, True): "Called: convert",
            (False, True): "Called: cash",
        }
        return [
            [names[bool(c), bool(k)] for c, k in zip(conv, call)]
            for conv, call in zip(self.convert, self.called)
        ]


def accrued_interest(inp: ConvertibleInputs, step: int) -> float:
    """Coupon earned since the last coupon date; the full coupon on a coupon date."""
    since_coupon = step % inp.steps_per_year
    if since_coupon == 0:
        return inp.coupon if step > 0 else 0.0
    return inp.coupon * since_coupon / inp.steps_per_year


def _call_allowed(inp: ConvertibleInputs, time: float, stock: np.ndarray) -> np.ndarray:
    """True at the nodes where the contract lets the issuer call."""
    if inp.call_price is None or time < inp.call_start - 1e-9:  # allow for rounding in i * dt
        return np.zeros(len(stock), dtype=bool)
    if inp.call_trigger is None:
        return np.ones(len(stock), dtype=bool)
    return stock >= inp.call_trigger * inp.conversion_price


def price_convertible(inp: ConvertibleInputs, american: bool = True) -> ConvertibleResult:
    """
    Value the convertible by stepping back from maturity to today.

    american : True -> the holder may convert at any node, including today;
               False -> conversion at maturity only (European), or if called
    """
    steps_per_year = inp.steps_per_year
    tree = build_stock_tree(inp)
    n = inp.steps
    recovery_payoff = inp.recovery * inp.face

    # Maturity: redeem (face + last coupon) or convert
    redeem = inp.face + inp.coupon
    conversion = inp.diluted_ratio * tree.prices[n]
    V = np.maximum(redeem, conversion)
    values = [V]
    convert = [conversion > redeem]
    called = [np.zeros(n + 1, dtype=bool)]

    for i in range(n - 1, -1, -1):
        expected = tree.p * V[1:] + (1.0 - tree.p) * V[:-1]
        pd = inp.pd_at(tree.prices[i])
        cont = inp.df_step * ((1.0 - pd) * expected + pd * recovery_payoff)
        if i > 0:
            hold = cont + (inp.coupon if i % steps_per_year == 0 else 0.0)
            conversion = inp.diluted_ratio * tree.prices[i]
            exercise = (conversion > hold) & american
            V = np.where(exercise, conversion, hold)

            # Issuer calls if holding is worth more than the cash it would pay. Where the
            # holder was converting anyway, the call changes nothing.
            is_called = np.zeros(i + 1, dtype=bool)
            if inp.call_price is not None:
                cash = inp.call_price + accrued_interest(inp, i)
                is_called = _call_allowed(inp, i * inp.dt, tree.prices[i]) & (hold > cash) & ~exercise
                V = np.where(is_called, np.maximum(cash, conversion), V)
                exercise = exercise | (is_called & (conversion > cash))
            convert.append(exercise)
            called.append(is_called)
        else:
            conversion = inp.diluted_ratio * tree.prices[0]  # today: no coupon, no call
            exercise = (conversion > cont) & american
            V = np.where(exercise, conversion, cont)
            convert.append(exercise)
            called.append(np.array([False]))
        values.append(V)

    # Lists were filled from maturity backwards; flip so index i = step i
    return ConvertibleResult(
        price=float(V[0]), tree=tree, values=values[::-1], convert=convert[::-1], called=called[::-1]
    )


# --------------------------------------------------------------------------- #
# Bond floor and Black-Scholes cross-check
# --------------------------------------------------------------------------- #
def bond_floor(inp: ConvertibleInputs) -> float:
    """
    Straight bond with the same default model, from discounted expected cash flows.
    Each step pays the promised cash flow on survival, or recovery on default.

    With default_beta > 0 default depends on the stock path, so there is no simple
    sum: the bond is priced on the same tree with conversion and call removed.
    """
    if inp.default_beta > 0:
        straight = replace(inp, conversion_ratio=0.0, sigma=inp.vol, vol_surface=None,
                           call_price=None, call_trigger=None)
        return price_convertible(straight).price

    k = np.arange(1, inp.steps + 1)
    promised = np.where(k % inp.steps_per_year == 0, inp.coupon, 0.0)
    promised[-1] += inp.face

    pd = inp.pd_step
    expected = (1.0 - pd) * promised + pd * inp.recovery * inp.face
    return float(np.sum(inp.df_step**k * (1.0 - pd) ** (k - 1) * expected))


def bs_option_per_share(inp: ConvertibleInputs) -> float:
    """Black-Scholes call on one share, struck at the effective conversion strike."""
    return bs_call(inp.spot, inp.effective_strike, inp.maturity, inp.r_c, inp.q_c, inp.vol)


def european_convertible(inp: ConvertibleInputs) -> float:
    """Excel cross-check: bond floor + ratio * BS call (the call ignores default)."""
    return bond_floor(inp) + inp.diluted_ratio * bs_option_per_share(inp)


def european_convertible_default_adjusted(inp: ConvertibleInputs) -> float:
    """
    Same, but the share payoff is only received if the issuer survives to maturity,
    so the call is multiplied by the survival probability exp(-lambda * T).
    Needs default to be independent of the stock (beta = 0).
    """
    if inp.default_beta > 0:
        raise ValueError("the default-adjusted formula only holds for default_beta = 0")
    survival = math.exp(-inp.hazard * inp.maturity)
    return bond_floor(inp) + inp.diluted_ratio * survival * bs_option_per_share(inp)


# --------------------------------------------------------------------------- #
# Studies
# --------------------------------------------------------------------------- #
def convergence_study(inp: ConvertibleInputs, step_counts) -> list[tuple[int, float, float]]:
    """(N, American value, European value) for each step count N."""
    rows = []
    for n in step_counts:
        at_n = replace(inp, steps=n)
        rows.append((n, price_convertible(at_n).price, price_convertible(at_n, american=False).price))
    return rows


def early_exercise_premium(inp: ConvertibleInputs) -> float:
    """American minus European convertible on the same tree."""
    return price_convertible(inp).price - price_convertible(inp, american=False).price


def gap_breakdown(inp: ConvertibleInputs, large_n: int = 1000) -> dict[str, float]:
    """
    Split (tree - Black-Scholes) at inp.steps into three parts that sum exactly:
      default : large-N European tree minus BS, which ignores default on the shares
      steps   : European tree at inp.steps minus European tree at large_n
      early   : American minus European at inp.steps
    """
    american = price_convertible(inp).price
    european = price_convertible(inp, american=False).price
    european_fine = price_convertible(replace(inp, steps=large_n), american=False).price
    bs = european_convertible(inp)
    return {
        "default": european_fine - bs,
        "steps": european - european_fine,
        "early": american - european,
        "total": american - bs,
    }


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
