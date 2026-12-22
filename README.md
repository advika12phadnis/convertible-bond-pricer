# Convertible Bond Pricer

A convertible bond pays coupons and principal like an ordinary bond, but the holder can swap it for a fixed number of the issuer's shares. It is worth at least as much as the straight bond, and the extra value is the conversion option.

This repo turns a 5-step Excel model of an NVIDIA convertible into tested Python, then extends it. Work in progress: the N-step engine is done; a volatility surface, issuer call, stock-dependent default and dilution come next.

## Model

A Cox-Ross-Rubinstein stock tree with issuer default risk, valued backwards from maturity.

```
u = exp(σ√Δt),  d = 1/u,  p = (exp((r_c − q_c)Δt) − d) / (u − d)
λ = spread / (1 − R),  PD = 1 − exp(−λΔt),  DF = exp(−r_c Δt)

Maturity:  V = max(Face + C, ratio × S)
Continue:  cont = DF × [(1 − PD)(p V_up + (1 − p) V_down) + PD × R × Face]
Earlier:   V = max(C + cont, ratio × S)      C only on annual coupon dates
Today:     V = cont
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

So most of the gap is a difference in default treatment, and adding steps does not close it. Multiplying the call by the survival probability exp(−λT) gives 1,676.94, which the European tree matches to within $0.10 at N = 1,000.

### Early conversion and the dividend yield

![Early-exercise premium](charts/early_exercise_premium.png)

American minus European value at N = 1,000. Only the 0.46% yield is market data; the others are hypothetical.

| Dividend yield | 0% | 0.46% | 1% | 2% | 3% | 4% | 5% | 6% |
|---|---|---|---|---|---|---|---|---|
| Premium ($) | 5.71 | 11.03 | 19.06 | 38.19 | 60.43 | 84.24 | 109.04 | 134.55 |
| Premium with no default risk ($) | 0.00 | 4.34 | 10.15 | 25.65 | 45.77 | 68.11 | 91.60 | 115.81 |

A higher dividend makes early conversion more valuable, because a bondholder does not receive the dividends. Default risk is a second reason to convert early: it accounts for the whole premium at a 0% yield.

## Run it

```bash
pip install -r requirements.txt
python demo.py      # results tables + charts
pytest -v           # tests
```

## Tests

| Test | What it checks |
|---|---|
| Excel targets (9 tests) | Every Excel output matches to 1e-6 |
| Excel decisions | Convert/Hold matches the Excel at every node |
| Decisions agree with values | Convert nodes are worth exactly the shares |
| No conversion = bond floor | Tree reduces to the straight bond, for N = 5 to 250 |
| Coupons independent of N | Default-free bond matches a hand calculation at any N |
| Steps that miss coupon dates | Rejected with an error |
| European tree = default-adjusted BS | Within $0.10 at N = 1,000 |
| Value has converged | N = 500 and N = 1,000 agree within $0.10 |
| Gap breakdown | The three parts sum to the Excel's −35.07 |
| Premium rises with dividend | Early-exercise premium increases with the yield |

## Assumptions and limitations

- One flat volatility, one flat interest rate and a constant default intensity
- The stock does not fall when the issuer defaults; the holder simply receives 40% of face
- The stock's growth rate is not raised to compensate for default risk, which follows the Excel and lowers the value of the share payoff
- Continuous dividend yield; no issuer call and no dilution yet

## Next steps

- Sinking-fund and floating-rate features
- Bid-offer spread as a liquidity measure, to test whether convertible mispricing tracks liquidity and funding stress
- Applying the pricer to a real convertible issue with market prices
