"""
Prints the Excel replica and the N-step studies, and saves the charts to charts/.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to file, no window
import matplotlib.pyplot as plt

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

CHART_DIR = Path(__file__).parent / "charts"
STEP_COUNTS = (5, 10, 25, 50, 100, 250, 500, 1000)
DIVIDEND_YIELDS = (0.0, 0.0046, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06)
LARGE_N = 1000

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

    plot_convergence(rows, european, adjusted)
    plot_dividend_premium(DIVIDEND_YIELDS, premiums)
    print(f"\nCharts saved to {CHART_DIR.name}/")
