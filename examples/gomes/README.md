# Costly external finance and investment — Gomes (2001)

## Mechanism

A firm with capital `k` and idiosyncratic profitability `z` chooses next period's capital `k'`.
Gross investment `i = k' − (1−δ)k` pays a convex adjustment cost `(φ/2)·i²/k`, and is financed
first from operating profit `z·k^α`. The payout `d = z·k^α − i − (φ/2)·i²/k` goes to
shareholders; when it would be negative the firm issues equity for the shortfall at a cost
`λ₀ + λ₁·(−d)`. The shareholder's flow is therefore kinked at zero payout, and a firm short of
cash often stops exactly there, investing what its cash flow pays for. The paper's point is
about measurement: under decreasing returns average q `V/k` differs from marginal q, and cash
flow, which moves with profitability, picks up the gap. Cash flow therefore enters an
average-q investment regression even when equity is free, so cash-flow sensitivity does not
identify financing constraints. Prices are exogenous (partial equilibrium).

## Chain

```julia
invest = ArgmaxStage(layout; axis = :k,
    reward = (; before, after, z) -> shareholder_flow(p, payout(p, before, after, z))) ∘
    TimeDiscountingStage(layout; β = 1 / (1 + p.r))
shock  = MarkovStage(layout; axis = :z, transition_matrix = P_z')

firm = invest ∘ shock
```

| Stage | Role |
|---|---|
| `ArgmaxStage` on `:k` | From `k`, choose `k'` on a log-spaced grid; the reward reads `before = k`, `after = k'` and the current `z`, and pays the payout less the issuance cost when the payout is negative. |
| `TimeDiscountingStage` | Discounts the continuation by `β = 1/(1+r)`. |
| `MarkovStage` on `:z` | Profitability moves along a Rouwenhorst AR(1)-in-logs chain (`ρ = 0.8`, `σ = 0.25`, 7 states). |

The block opens with `z` known, so its start value is the cum-dividend firm value `V(k, z)`.
The driver reads the chosen `k'` and the discounted continuation `β·E[V(k', z′) | z]` as the
`k_next` and `continuation` policies tabulated on the investment argmax; the slope of
`continuation` in `k'` is marginal q.

## Results

Baseline `α = 0.6`, `δ = 0.15`, `φ = 0.1`, `λ₀ = 0.05`, `λ₁ = 0.10`, `r = 0.04`, 120 capital
points on `[1, 300]`, compared against the same firm with `λ₀ = λ₁ = 0`:

| | Costly equity | Free equity |
|---|---|---|
| ΣΛ | 1.00000000 | 1.00000000 |
| mean k | 23.626 | 24.520 |
| mean i/k | 0.1725 | 0.1850 |
| share issuing equity | 0.0283 | 0.2239 |
| share at the zero-payout kink | 0.3279 | 0.0683 |
| i/k on average q, CF/k: q coefficient | 0.034 | 0.041 |
| i/k on average q, CF/k: CF/k coefficient | 1.978 | 2.866 |
| i/k on marginal q, CF/k: q coefficient | 1.956 | 9.484 |
| i/k on marginal q, CF/k: CF/k coefficient | 1.202 | 0.155 |

The property checked is Gomes's: in a regression of `i/k` on average q and cash flow, the
cash-flow coefficient is large without any financing friction (2.866 with free equity) and is
no smaller than with costly equity (1.978), so a positive cash-flow coefficient says nothing
about financing constraints. The run prints `true` for this check. The coefficients are those
of a weighted least-squares fit over the stationary distribution, a population regression
with no sampling error, so "significant" here means large.

With free equity the first-order condition `1 + φ·i/k = q` holds, so on marginal q the
coefficient is close to `1/φ = 10` and cash flow adds little (0.155). With costly equity a
third of firms bunch at zero payout and investment loads on cash flow (1.202) even on
marginal q. Mean `i/k` rises in `z` in
both (from −0.042 to 0.493 with costly equity). Costly issuance cuts the share of firms
issuing from 22% to 3%. No mass sits on the grid edges. The run takes about 20 seconds.

## Relative to the paper

Gomes solves a general equilibrium with aggregate shocks and a fixed operating cost, and runs
regressions on simulated panels. Here prices are fixed (`r = 0.04`),
there are no aggregate shocks or operating costs, capital lives on a discrete log-spaced grid,
average q is the cum-dividend value `V(k, z)/k`, and the regressions are population
regressions over the stationary distribution. Marginal q is a centred difference of the
discounted continuation on the capital grid.

```
julia --project=. examples/gomes/steady_state.jl
```
