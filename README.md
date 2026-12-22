# Convertible Bond Pricer

A convertible bond pays coupons and principal like an ordinary bond, but the holder can swap it for a fixed number of the issuer's shares. It is worth at least as much as the straight bond, and the extra value is the conversion option.

This repo turns a 5-step Excel model of an NVIDIA convertible into tested Python, then extends it. The extensions are a volatility surface, an issuer call, stock-dependent default risk and dilution.

## What this adds beyond the Excel

The Excel is a 5-step tree with constant inputs, and its notes list what that leaves out. The Python first reproduces it to 1e-6, then takes those points one at a time. Every extension is off by default.

| In the Excel | In this repo | Effect on value |
|---|---|---|
| 5 yearly steps, conversion checked once a year | Any multiple of 5 steps, with coupons kept on their annual dates | 1,666.53 → 1,688.01 at N = 1,000 |
| Notes that Black-Scholes assumes no default and infinite steps | Measures each cause of the −35.07 gap and adds a default-adjusted formula the tree converges to | Default −24.62, steps −11.69, early conversion +1.25 |
| Notes that a higher dividend makes early conversion more attractive | Prices the American and European versions side by side across dividend yields | Premium 11.03 at 0.46%, 134.55 at a hypothetical 6% |
| One at-the-money volatility | Volatility surface, read at the conversion option's own strike | +25.91 on an **illustrative** surface |
| No issuer call | Hard call, soft-call trigger and accrued interest | About −60 with **assumed** terms: 1,100 from year 3 |
| Constant default risk | Default risk that rises as the stock falls, set by β | +0.77 to −13.42 for an **assumed** β of 0.5 to 2 |
| No dilution | Each new share is worth S / (1 + dilution) | −12.47 to −112.48 for an **assumed** 1% to 10% dilution |

The parameter β, the call terms, the dilution levels and the volatility surface are not in the Excel and are not market data. Each effect is measured on its own at N = 1,000 against 1,688.01 (the first row is against the Excel value), so they should not be added together.

## Model

A Cox-Ross-Rubinstein stock tree with issuer default risk, valued backwards from maturity.

```
u = exp(σ√Δt),  d = 1/u,  p = (exp((r_c − q_c)Δt) − d) / (u − d)
λ = spread / (1 − R),  PD = 1 − exp(−λΔt),  DF = exp(−r_c Δt)

Maturity:  V = max(Face + C, ratio × S)
Continue:  cont = DF × [(1 − PD)(p V_up + (1 − p) V_down) + PD × R × Face]
Earlier:   V = max(C + cont, ratio × S)      C only on annual coupon dates
Today:     V = max(cont, ratio × S)          no coupon
```

The holder gives up the coupon due at a node by converting there. The number of steps must be a multiple of the maturity in years, so that every coupon falls exactly on a node.

## Inputs

| Input | Value | Type | Source |
|---|---|---|---|
| Face, coupon, maturity | $1,000, 4% annual, 5 years | Given | Exam question |
| Conversion ratio | 5 shares per bond | Given | Exam question |
| NVDA share price | $300 | Market data | Bloomberg NVDA US Equity HP, 15-Oct-2026 |
| Volatility | 35.356% | Market data | Bloomberg OVDV, longest-dated ATM implied vol, 15-Oct-2026 |
| Dividend yield | 0.46% annual | Market data | Bloomberg DVD, 15-Oct-2026 |
| Risk-free rate | 4.8933% annual | Market data | Bloomberg USGG5YR Index, 15-Oct-2026 |
| Credit spread | 0.4013% | Market data | Bloomberg YAS G-spread, NVDA 2% 06/15/2031, 15-Oct-2026 |
| Recovery rate | 40% | **Assumption** | Market convention |

The convertible itself is hypothetical: it comes from an exam question and is not a traded NVIDIA bond.

## Results

| | Excel replica (N = 5) | N = 1,000 |
|---|---|---|
| Convertible, American conversion | 1,666.53 | 1,688.01 |
| Convertible, conversion at maturity only | 1,665.29 | 1,676.98 |

Other Excel outputs: bond floor 943.41, conversion value today 1,500.00, conversion option 723.12, Black-Scholes European convertible 1,701.60.

### Value against the stock price

![Convertible profile](charts/profile.png)

At low share prices the convertible behaves like the straight bond; at high ones it behaves like five shares. In between it is worth more than either, because the holder has not yet had to choose. The bond floor is flat here because this chart uses constant default risk (β = 0).

### Convergence, and why the tree is below Black-Scholes

![Convergence](charts/convergence.png)

| N | 5 | 10 | 25 | 50 | 100 | 250 | 500 | 1,000 |
|---|---|---|---|---|---|---|---|---|
| American | 1,666.53 | 1,686.92 | 1,687.98 | 1,688.09 | 1,687.99 | 1,688.01 | 1,687.95 | 1,688.01 |
| European | 1,665.29 | 1,680.16 | 1,678.64 | 1,677.82 | 1,677.27 | 1,677.10 | 1,676.95 | 1,676.98 |

The 5-step tree is $35.07 below the Black-Scholes cross-check. That gap splits into:

| Source | Amount |
|---|---|
| The Black-Scholes call ignores default, while the tree pays the shares only if the issuer survives | −24.62 |
| Using only 5 steps | −11.69 |
| Early conversion | +1.25 |
| **Total** | **−35.07** |

The Excel notes both default and step count as causes; this shows how much each contributes. Most of the gap is a difference in default treatment, and adding steps does not close it. Multiplying the call by the survival probability exp(−λT) gives 1,676.94, which the European tree matches to within $0.10 at N = 1,000.

### Early conversion and the dividend yield

![Early-exercise premium](charts/early_exercise_premium.png)

American minus European value at N = 1,000. Only the 0.46% yield is market data; the others are hypothetical.

| Dividend yield | 0% | 0.46% | 1% | 2% | 3% | 4% | 5% | 6% |
|---|---|---|---|---|---|---|---|---|
| Premium ($) | 5.71 | 11.03 | 19.06 | 38.19 | 60.43 | 84.24 | 109.04 | 134.55 |
| Premium with no default risk ($) | 0.00 | 4.34 | 10.15 | 25.65 | 45.77 | 68.11 | 91.60 | 115.81 |

A higher dividend makes early conversion more valuable, because a bondholder does not receive the dividends. Default risk is a second reason to convert early: it accounts for the whole premium at a 0% yield.

### Volatility surface instead of one ATM vol

**The surface used here is illustrative, not market data.** It is a made-up equity skew in `data/sample_vol_surface.csv`. Its 5-year ATM vol is set equal to the flat vol input, so the comparison shows the effect of skew alone.

![Flat vol against surface vol](charts/vol_surface.png)

| N = 1,000 | Vol | Convertible | Conversion option |
|---|---|---|---|
| Flat ATM vol | 35.36% | 1,688.01 | 744.32 |
| Surface vol at K = 208 (illustrative) | 39.13% | 1,713.92 | 770.23 |
| Difference | +3.78 pts | +25.91 | +25.91 |

Converting at maturity means giving up $1,040 for 5 shares, so the option's strike is 1,040 / 5 = $208, or 69% of the share price. The ATM vol belongs to a $300 strike, which is a different option. Equity markets usually price low strikes at a higher vol, because investors pay up for protection against falls and because falling shares tend to become more volatile. Using the vol at the option's own strike therefore usually raises the convertible's value.

`VolSurface` interpolates linearly in vol across strikes and linearly in total variance (σ²T) across expiries, and is flat outside the grid. To use a real surface, export it in the same CSV format and change `SURFACE_FILE` and `SURFACE_LABEL` in `demo.py`. Include a column at or below 69% moneyness, or the vol at K = 208 will be the edge of the grid. Real exports in `data/` are ignored by git.

### Issuer call

From `call_start` on, the issuer calls at any node where holding is worth more than the cash it would pay: the call price plus accrued interest (the coupon earned since the last coupon date, or the full $40 on a coupon date). The holder then takes the larger of that cash and the shares. A holder who converts does not receive accrued interest. A soft call adds a condition: the share price must be at least `call_trigger` × the conversion price (1,000 / 5 = $200, so a 130% trigger is $260).

**The call terms are assumptions**; the exam question does not give any. Call price $1,100, flat ATM vol, N = 1,000:

| Call starts | Hard call | Soft call, 130% trigger |
|---|---|---|
| Year 1 | 1,526.48 | 1,555.01 |
| Year 2 | 1,583.76 | 1,608.17 |
| Year 3 | 1,627.65 | 1,645.88 |
| Year 4 | 1,662.83 | 1,673.34 |
| Not callable | 1,688.01 | 1,688.01 |

A call from year 3 costs the holder about $60. At $300 the shares held through the bond are already worth $1,500, well above the call price, so the issuer usually calls to force conversion rather than to pay cash. The holder loses the remaining coupons and the downside protection. The soft call is worth more to the holder because it blocks calls when the share price is below $260.

### Default risk that rises as the stock falls

The Excel uses the same default probability at every node. Here each node has its own intensity, which depends on the share price there:

```
λ(S) = λ₀ × (S / S₀)^(−β)
```

λ₀ still comes from the credit spread. β sets how strongly default risk reacts: at β = 0 it is constant, as in the Excel, and at β = 1 it doubles when the share price halves. **β is an assumption**, not an estimate from market data.

![Value against beta](charts/default_beta.png)

| β (N = 1,000) | 0 | 0.5 | 1 | 1.5 | 2 |
|---|---|---|---|---|---|
| Convertible | 1,688.01 | 1,688.78 | 1,687.43 | 1,683.04 | 1,674.59 |
| Bond floor | 943.68 | 942.60 | 939.87 | 934.74 | 926.11 |
| Default probability per year at S = $150 | 0.67% | 0.94% | 1.33% | 1.87% | 2.64% |

A higher β always lowers the bond floor, but it barely moves the convertible until β is above 1. Two effects offset each other. When the stock falls, default becomes more likely just as the holder relies on the bond. When the stock rises, default becomes less likely, which protects the large conversion payoffs. In the 5-step tree with β = 1, the value after one down move falls by $9.17 and the value after one up move rises by $14.14.

λ₀ is held fixed as β changes, so with a high β the straight bond is worth less than the market spread implies. A calibrated version would lower λ₀ to keep the straight bond at its market price.

### Dilution

When holders convert, the company issues new shares, so each share is worth slightly less. The conversion value becomes

```
ratio × S / (1 + dilution),   dilution = new shares ÷ existing shares if every bond converts
```

This also raises the effective strike, from $208 to $208 × (1 + dilution). **The dilution levels are assumptions**; the exam question gives no issue size.

| Dilution (N = 1,000) | 0% | 1% | 2.5% | 5% | 10% |
|---|---|---|---|---|---|
| Convertible | 1,688.01 | 1,675.54 | 1,657.44 | 1,628.64 | 1,575.53 |
| Conversion value today | 1,500.00 | 1,485.15 | 1,463.41 | 1,428.57 | 1,363.64 |

The convertible loses less than its conversion value does, because the bond floor is not diluted. Dilution matters most when the issue is large relative to the company.

## Run it

```bash
pip install -r requirements.txt
python demo.py      # results tables + charts
pytest -v           # tests
```

## Files

| File | Contents |
|---|---|
| `convertible.py` | Inputs, stock tree, pricer, bond floor and studies |
| `black_scholes.py` | European call price |
| `vol_surface.py` | Volatility surface and CSV loader |
| `demo.py` | Prints every results table and saves the charts |
| `test_convertible.py` | All tests |
| `data/sample_vol_surface.csv` | Illustrative surface, not market data |

## Tests

| Test | What it checks |
|---|---|
| Excel targets (9 tests) | Every Excel output matches to 1e-6 |
| Excel decisions | Convert/Hold matches the Excel decision cells at every node |
| Decisions agree with values | Convert nodes are worth exactly the shares |
| No conversion = bond floor | Tree reduces to the straight bond, for N = 5 to 250 |
| Coupons independent of N | Default-free bond matches a hand calculation at any N |
| Steps that miss coupon dates | Rejected with an error |
| European tree = default-adjusted BS | Within $0.10 at N = 1,000 |
| Value has converged | N = 500 and N = 1,000 agree within $0.10 |
| Gap breakdown | The three parts sum to the Excel's −35.07 |
| Premium rises with dividend | Early-exercise premium increases with the yield |
| Flat surface = flat vol | Same price when every vol on the grid is equal |
| Grid points and strike interpolation | Exact at grid points, linear in vol between strikes |
| Expiry interpolation | Total variance lies between its neighbours, on a straight line |
| Extrapolation | Flat beyond every edge |
| CSV loader (6 tests) | Reads percent or decimals; rejects mixed units, gaps and bad grids; sample is labelled illustrative |
| Skew raises the price | Surface vol at K = 208 is above ATM, and so is the price |
| Callable ≤ non-callable (12 cases) | An issuer option never helps the holder |
| Unreachable call price, or call from maturity | Same price as non-callable |
| Later call start | Higher value |
| Soft call | Lies between the hard call and no call |
| Called node by hand | Year 4 at S = 300 is forced to 5 × 300 = 1,500 |
| Accrued interest (2 tests) | Builds up between coupon dates and is paid on a cash call |
| Callable straight bond | Holder is paid cash and value is capped at the call price plus the coupon |
| Bad call terms (3 tests) | Rejected with an error |
| β = 0 | Same default probability at every stock price, and the Excel value |
| β = 1 | Default intensity doubles when the stock halves |
| β in down-states (3 tests) and up-states | Lowers value at every node below today's price; raises it after an up move |
| β and the bond floor (2 tests) | Higher β lowers the floor; the tree-priced floor joins the formula at β = 0 |
| β with no credit spread | No effect |
| β limits | Negative β, or the default-adjusted formula with β > 0, gives an error |
| Zero dilution | Excel value |
| More dilution (2 tests) | Lower value |
| Dilution by hand | At 25%, five shares price exactly like four undiluted ones |
| Dilution and the straight bond | Bond floor is unchanged, and extreme dilution leaves only the floor |
| Diluted European tree | Within $0.10 of the default-adjusted formula |
| Soft-call trigger | Uses the contract conversion price, not the diluted one |
| Negative dilution | Rejected with an error |
| All extensions together | Worth less than without the call, and at least the diluted shares at every later node |
| No default, no dividend | American tree is within $0.10 of bond + ratio × BS call at N = 1,000; the rest is binomial error |
| Floor and conversion value (6 share prices) | Convertible is never worth less than either |
| Deep in the money | Holder converts today, at exactly the share value |
| Higher vol | Higher value |

## Assumptions and limitations

- One volatility for the whole tree, even with a surface: it is matched to the conversion strike at maturity, not to every node
- One flat interest rate and, unless β is set, a constant default intensity
- The stock does not fall when the issuer defaults; the holder simply receives 40% of face
- The stock's growth rate is not raised to compensate for default risk, which follows the Excel and lowers the value of the share payoff
- Continuous dividend yield
- The issuer calls as soon as it pays to, with no notice period, and a soft-call trigger looks at one day's price rather than an average
- Dilution assumes every bond converts and that today's share price does not already reflect it; a market price often does once a convertible has been announced

## Next steps

- Sinking-fund and floating-rate features
- Bid-offer spread as a liquidity measure, to test whether convertible mispricing tracks liquidity and funding stress
- Applying the pricer to a real convertible issue with market prices
