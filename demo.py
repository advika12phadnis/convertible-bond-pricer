"""
Prints the Excel replica, the N-step studies, the vol-surface comparison,
the issuer call, stock-dependent default and dilution, and saves the charts to charts/.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to file, no window
import matplotlib.pyplot as plt
import numpy as np

from convertible import (
    ConvertibleInputs,
    bond_floor,
    bs_option_per_share,
    build_stock_tree,
    convergence_study,
    early_exercise_premium,
    european_convertible,
    european_convertible_default_adjusted,
    gap_breakdown,
    price_convertible,
)
from vol_surface import VolSurface

CHART_DIR = Path(__file__).parent / "charts"
STEP_COUNTS = (5, 10, 25, 50, 100, 250, 500, 1000)
DIVIDEND_YIELDS = (0.0, 0.0046, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06)
LARGE_N = 1000
PROFILE_SPOTS = np.linspace(10, 600, 60)

# Assumed call terms: the exam question does not give any
CALL_PRICE = 1100.0
CALL_STARTS = (1, 2, 3, 4)
CALL_TRIGGER = 1.30

# Assumed range for how strongly default risk reacts to the stock price
DEFAULT_BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)

# Assumed: the exam question gives no issue size, so dilution is unknown
DILUTIONS = (0.0, 0.01, 0.025, 0.05, 0.10)

# To use a real surface, change both lines: the label is printed on the chart
SURFACE_FILE = Path(__file__).parent / "data" / "sample_vol_surface.csv"
SURFACE_LABEL = "illustrative surface, not market data"

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def save(fig, name: str) -> None:
    CHART_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / name, dpi=160, facecolor="white")
    plt.close(fig)


def plot_profile(inp: ConvertibleInputs, spots) -> None:
    """The classic convertible picture: value against stock price, above floor and parity."""
    cases = [replace(inp, spot=float(s)) for s in spots]
    floor = bond_floor(inp)
    today = price_convertible(inp).price
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(spots, [x.parity for x in cases], color=MUTED, linewidth=1.5, linestyle="--")
    ax.axhline(floor, color=MUTED, linewidth=1.5, linestyle=":")
    ax.plot(spots, [price_convertible(x).price for x in cases], color=BLUE, linewidth=2.4)
    ax.plot(inp.spot, today, color=BLUE, marker="o", markersize=8)
    ax.annotate(f"Today: S = {inp.spot:,.0f}, value {today:,.0f}", (inp.spot, today), xytext=(-12, 8),
                textcoords="offset points", ha="right", color=INK, fontsize=9)
    ax.text(600, floor - 40, f"Bond floor: {floor:,.0f}", ha="right", va="top", color=MUTED, fontsize=9)
    ax.text(100, 430, "Conversion value\n(5 shares)", ha="left", va="top", color=MUTED, fontsize=9)
    ax.text(470, 2640, "Convertible", ha="right", color=INK, fontsize=10)
    ax.set_xlim(0, 610)
    ax.set_ylim(0, 3200)
    style_axes(ax, "Convertible value against stock price", "NVDA share price ($)", "Value per bond ($)")
    save(fig, "profile.png")


def plot_convergence(rows, bs: float, bs_adjusted: float) -> None:
    n, american, european = zip(*rows)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axhline(bs, color=MUTED, linewidth=1.3, linestyle="--")
    ax.axhline(bs_adjusted, color=MUTED, linewidth=1.3, linestyle=":")
    ax.plot(n, american, color=BLUE, linewidth=2, marker="o", markersize=6, label="Tree, American conversion")
    ax.plot(n, european, color=ORANGE, linewidth=2, marker="s", markersize=6, label="Tree, conversion at maturity only")
    ax.text(5, bs + 0.8, f"Black-Scholes, Excel version: {bs:,.1f}", color=MUTED, fontsize=9)
    ax.text(1000, bs_adjusted - 2.4, f"Black-Scholes, default-adjusted: {bs_adjusted:,.1f}",
            color=MUTED, fontsize=9, ha="right")
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{k:,}" for k in n])
    ax.minorticks_off()
    ax.set_ylim(1662, 1706)
    style_axes(ax, "Convertible value against number of tree steps", "Steps N (log scale)", "Value per bond ($)")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.76), labelcolor=INK, fontsize=9)
    save(fig, "convergence.png")


def plot_dividend_premium(yields, premiums) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot([100 * q for q in yields], premiums, color=BLUE, linewidth=2, marker="o", markersize=6)
    ax.annotate(f"NVDA, 0.46%: ${premiums[1]:.1f}", (0.46, premiums[1]), xytext=(0.75, premiums[1] - 7),
                color=INK, fontsize=9)
    ax.set_ylim(0, None)
    style_axes(ax, "Early-exercise premium against dividend yield", "Dividend yield (%)",
               "American minus European ($)")
    save(fig, "early_exercise_premium.png")


def plot_surface_comparison(flat: ConvertibleInputs, skewed: ConvertibleInputs) -> None:
    """Left: where the two vols sit on the skew. Right: what each one does to the price."""
    surface = skewed.vol_surface
    points = [(1.0, flat, BLUE, "o", "Flat ATM vol"), (skewed.effective_strike / flat.spot, skewed, ORANGE, "s", "Surface vol")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6))

    m = np.linspace(surface.moneyness[0], surface.moneyness[-1], 200)
    left.plot(100 * m, [100 * surface.vol(k * flat.spot, flat.maturity) for k in m], color=MUTED, linewidth=2)
    for moneyness, inp, color, marker, label in points:
        left.plot(100 * moneyness, 100 * inp.vol, color=color, marker=marker, markersize=9, linestyle="none", label=label)
        left.annotate(f"K = {moneyness * flat.spot:,.0f}: {inp.vol:.1%}", (100 * moneyness, 100 * inp.vol),
                      xytext=(9, 7), textcoords="offset points", color=INK, fontsize=9)
    style_axes(left, f"{flat.maturity}-year implied vol by strike", "Strike / spot (%)", "Implied vol (%)")
    left.legend(frameon=False, loc="upper right", labelcolor=INK, fontsize=9)

    vols = np.linspace(0.30, 0.45, 16)
    right.plot(100 * vols, [price_convertible(replace(flat, sigma=v)).price for v in vols], color=MUTED, linewidth=2)
    for _, inp, color, marker, _ in points:
        price = price_convertible(inp).price
        right.plot(100 * inp.vol, price, color=color, marker=marker, markersize=9)
        right.annotate(f"{price:,.0f}", (100 * inp.vol, price), xytext=(8, -14), textcoords="offset points",
                       color=INK, fontsize=9)
    style_axes(right, "Convertible value by vol", "Vol used in the tree (%)", "Value per bond ($)")
    fig.text(0.5, 0.005, f"Source: {SURFACE_LABEL}", ha="center", color=MUTED, fontsize=9)
    CHART_DIR.mkdir(exist_ok=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    fig.savefig(CHART_DIR / "vol_surface.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_default_beta(betas, values, floors) -> None:
    """Two panels with the same y-axis span, so the slopes can be compared."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    panels = [(axes[0], values, BLUE, "Convertible value"), (axes[1], floors, ORANGE, "Bond floor (straight bond)")]
    for ax, series, color, title in panels:
        ax.plot(betas, series, color=color, linewidth=2, marker="o", markersize=6)
        for k, offset in ((0, 9), (len(betas) - 1, -17)):  # label above the first point, below the last
            ax.annotate(f"{series[k]:,.0f}", (betas[k], series[k]), xytext=(0, offset), textcoords="offset points",
                        ha="center", color=INK, fontsize=9)
        ax.set_ylim(max(series) - 22, max(series) + 4)
        style_axes(ax, title, "β (assumed)", "Value per bond ($)")
    fig.tight_layout(w_pad=3)
    save(fig, "default_beta.png")


if __name__ == "__main__":
    inp = ConvertibleInputs()
    fine = replace(inp, steps=LARGE_N)
    price, floor, european = price_convertible(inp).price, bond_floor(inp), european_convertible(inp)

    print("1. Excel replica (5 annual steps)")
    for label, value in [
        ("Up probability p", build_stock_tree(inp).p),
        ("Default probability per step", inp.pd_step),
        ("Convertible value", price),
        ("Bond floor", floor),
        ("Conversion value today", inp.parity),
        ("Conversion option", price - floor),
        ("BS call per share", bs_option_per_share(inp)),
        ("European convertible (BS)", european),
        ("Tree - BS", price - european),
    ]:
        print(f"   {label:<30}{value:14.6f}")

    rows = convergence_study(inp, STEP_COUNTS)
    adjusted = european_convertible_default_adjusted(fine)
    print("\n2. Convergence")
    print(f"   {'N':>5}{'American':>12}{'European':>12}")
    for n, american, euro in rows:
        print(f"   {n:>5}{american:>12.2f}{euro:>12.2f}")
    print(f"   Black-Scholes, Excel version:     {european:9.2f}")
    print(f"   Black-Scholes, default-adjusted:  {adjusted:9.2f}")

    gap = gap_breakdown(inp, LARGE_N)
    print("\n3. Why the 5-step tree is below Black-Scholes")
    print(f"   BS ignores default on the shares  {gap['default']:8.2f}")
    print(f"   Only 5 steps                      {gap['steps']:8.2f}")
    print(f"   Early conversion                  {gap['early']:8.2f}")
    print(f"   Total                             {gap['total']:8.2f}")

    premiums = [early_exercise_premium(replace(fine, dividend_yield=q)) for q in DIVIDEND_YIELDS]
    no_default = [early_exercise_premium(replace(fine, dividend_yield=q, credit_spread=0.0)) for q in DIVIDEND_YIELDS]
    print(f"\n4. Early-exercise premium at N = {LARGE_N} (yields other than 0.46% are hypothetical)")
    print(f"   {'Div. yield':>10}{'Premium':>12}{'No default':>12}")
    for q, prem, clean in zip(DIVIDEND_YIELDS, premiums, no_default):
        print(f"   {q:>10.2%}{prem:>12.2f}{clean:>12.2f}")

    skewed = replace(fine, vol_surface=VolSurface.from_csv(SURFACE_FILE, spot=inp.spot))
    print(f"\n5. Flat ATM vol against surface vol at N = {LARGE_N} ({SURFACE_LABEL})")
    print(f"   Effective strike {skewed.effective_strike:.0f} = {skewed.effective_strike / inp.spot:.1%} of spot")
    print(f"   {'':<16}{'Vol':>9}{'Convertible':>13}{'Option':>10}")
    for label, case in (("Flat ATM vol", fine), ("Surface vol", skewed)):
        value = price_convertible(case).price
        print(f"   {label:<16}{case.vol:>9.2%}{value:>13.2f}{value - bond_floor(case):>10.2f}")

    print(f"\n6. Issuer call at {CALL_PRICE:,.0f}, N = {LARGE_N}, flat vol (call terms are assumptions)")
    print(f"   Not callable: {price_convertible(fine).price:,.2f}")
    print(f"   {'Call starts':<14}{'Hard call':>11}{f'Soft {CALL_TRIGGER:.0%}':>11}")
    for start in CALL_STARTS:
        hard = replace(fine, call_price=CALL_PRICE, call_start=start)
        soft = replace(hard, call_trigger=CALL_TRIGGER)
        print(f"   {f'Year {start}':<14}{price_convertible(hard).price:>11.2f}{price_convertible(soft).price:>11.2f}")

    by_beta = [replace(fine, default_beta=b) for b in DEFAULT_BETAS]
    values, floors = [price_convertible(x).price for x in by_beta], [bond_floor(x) for x in by_beta]
    print(f"\n7. Stock-dependent default, N = {LARGE_N}, flat vol, no call (beta is an assumption)")
    print(f"   {'Beta':>5}{'Convertible':>13}{'Bond floor':>12}{'PD/yr at $150':>15}")
    for x, value, floor_b in zip(by_beta, values, floors):
        pd_150 = replace(x, steps=x.maturity).pd_at(np.array([150.0]))[0]
        print(f"   {x.default_beta:>5.2f}{value:>13.2f}{floor_b:>12.2f}{pd_150:>15.2%}")

    print(f"\n8. Dilution, N = {LARGE_N}, flat vol, no call (dilution is an assumption)")
    print(f"   {'Dilution':>9}{'Convertible':>13}{'Change':>10}{'Conversion value':>18}")
    for dilution in DILUTIONS:
        x = replace(fine, dilution=dilution)
        value = price_convertible(x).price
        print(f"   {dilution:>9.1%}{value:>13.2f}{value - values[0]:>10.2f}{x.parity:>18.2f}")

    plot_default_beta(DEFAULT_BETAS, values, floors)
    plot_surface_comparison(fine, skewed)
    plot_profile(replace(inp, steps=500), PROFILE_SPOTS)
    plot_convergence(rows, european, adjusted)
    plot_dividend_premium(DIVIDEND_YIELDS, premiums)
    print(f"\nCharts saved to {CHART_DIR.name}/")
