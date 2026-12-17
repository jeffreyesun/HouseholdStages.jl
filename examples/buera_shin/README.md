# Occupational choice under a collateral constraint — Buera and Shin (2013)

## Mechanism

Each period an agent with wealth `a` and entrepreneurial ability `z` chooses to work for the wage
`w` or to run a firm. An entrepreneur rents capital `k ≤ λ·a` at user cost `r + δ`, hires labour at
`w`, and keeps the profit of the span-of-control technology `z·(k^α l^{1−α})^{1−ν}`. Labour is
chosen freely and capital is rented within the period, so profit has a closed form at
`k = min(λ·a, kᵘ(z))`, with `kᵘ(z)` the unconstrained scale. Either way the agent saves out of
cash-on-hand `(1+r)·a + income`. Ability is kept with probability `ψ` and otherwise redrawn from a
Pareto distribution. A poor agent cannot post the collateral that would make a firm pay, so the
wealth needed to enter falls with ability, and able-but-poor agents enter only after saving up.
In Buera and Shin that slow self-financing is why capital reallocates slowly after a financial
reform; this example solves steady states only and does not show the transition, which is the
caller's. Prices `w` and `r` are fixed.

## Chain

```
WealthChangeStage(:wealth) ∘ ConsumptionSavingsStage(:wealth) ∘ MarkovStage(:z) ∘ ArgmaxStage(:occupation)
```

| Stage | Role |
|---|---|
| `WealthChangeStage` | Cash-on-hand `(1+r)·a + w` for a worker, `(1+r)·a + π(a, z)` for an entrepreneur; the closure reads the `:occupation` axis and computes the collateral-capped profit in closed form. |
| `ConsumptionSavingsStage` | Chooses next wealth `a'` out of cash-on-hand, CRRA felicity. |
| `MarkovStage` | Ability transition: keep `z` with probability `ψ`, else redraw from the discretised Pareto. |
| `ArgmaxStage` | Two-option occupation choice for next period, knowing `(a', z')`; zero reward, independent of the incoming occupation. |

With the choice last, `V` at the start of the chain is the value of `(a, z, occupation)` at the
production point, and the stationary `Λ` at the end is the distribution there. The entry
threshold at each ability is the smallest wealth with `V(a, z, firm) > V(a, z, work)`.

## Results

Calibration: `α = 0.33`, `ν = 0.21`, `δ = 0.06`, `β = 0.904`, `σ = 1.5`, `ψ = 0.894`, Pareto tail
`η = 4.15` on 9 ability bins, `w = 1`, `r = 0.03`, `λ = 1.5`; 300 log-spaced wealth points.

```
mass ΣΛ               : 1.00000000
mean wealth           : 5.023
entrepreneur share    : 0.079
mean k per firm       : 40.918
firms at the limit    : 0.891
capital wedge         : 0.923   (mean log MPK − log(r+δ) among firms)
```

Entry threshold by ability: the three lowest bins (`z ≤ 1.31`) never run a firm; above them the
threshold falls from `a* = 8.41` at `z = 1.47` to `1.96`, `0.87`, `0.42`, `0.23` and `0.07` at
`z = 3.59`. More able agents enter with less wealth.

Loosening the collateral multiple:

| λ | entrepreneur share | firms at the limit | capital wedge | a* at z = 1.47 | a* at z = 1.68 |
|---|---|---|---|---|---|
| 1.0 | 0.047 | 0.896 | 1.194 | 12.61 | 3.00 |
| 1.5 | 0.079 | 0.891 | 0.923 | 8.41 | 1.96 |
| 3.0 | 0.097 | 0.765 | 0.556 | 4.16 | 1.00 |
| 10.0 | 0.155 | 0.552 | 0.205 | 1.25 | 0.32 |

A looser constraint lowers the wealth able agents need to enter, raises the entrepreneur share,
and shrinks both the share of firms at the collateral limit and the capital wedge.

```bash
julia --project=. examples/buera_shin/steady_state.jl
```

About 25 seconds, most of it compilation.
