# Krusell, Mukoyama and Şahin (2010), "Labour-Market Matching with Precautionary Savings and Aggregate Fluctuations"

## Mechanism

Workers are employed or unemployed and self-insure with one asset, a claim to capital and to the
firms' equity, which pay the same return. Jobs end at rate σ, and an unemployed worker finds one
with probability λ_w = χ·θ^(1−η), θ the vacancy-unemployment ratio. An unemployed worker gets home
production h. An employed worker's wage is Nash-bargained with its firm every period, and it
depends on the worker's wealth a: a poor worker has a poor outside option, since it has little to
live on if the job ends, so it settles for less. The wage function ω(a) rises steeply near the
borrowing limit and flattens toward the risk-neutral wage. Its slope gives a motive to save beyond
self-insurance, since saving raises next period's wage, and that motive keeps workers away from
the region where wages are low.

The block is the worker's problem, taking ω, θ and the interest rate r as given. The firm's value
of a match follows its worker's saving path, so it is a second block with the same timing. Each of
the three is an equilibrium object and the caller's. `steady_state.jl` bargains ω node by node,
holds θ at its calibrated value and backs out the vacancy cost from free entry, and clears the
asset market in r.

## Chains

```julia
receipt ∘ savings ∘ returns ∘ transition          # the worker, over (wealth, employment)
profit ∘ pay ∘ follow ∘ returns ∘ survive         # the filled job, over the worker's wealth
```

| Stage | Role |
|---|---|
| `IncomeStage` | Cash on hand: a + ω(a) employed, a + h unemployed. ω is read from `env` as its values on a coarse grid of a. |
| `ConsumptionSavingsStage` | Save s ≥ 0 and consume the rest, under log utility. |
| `WealthChangeStage` | Next period's wealth a′ = (1 + r − δ)·s. |
| `MarkovStage` (`:employment`) | Separation at σ; finding at λ_w(θ), θ from `env`. |
| `UtilityStage` | The firm's profit y − ω(a), y the match's output net of capital rent. |
| `IncomeStage` | The worker's wealth moves to its cash on hand. |
| `DeterministicContinuousStage` | The worker's wealth moves along the employed saving policy, read from `env`. |
| `WealthChangeStage` | The saving earns its return. |
| `TimeDiscountingStage` | The match survives at 1 − σ, discounted at 1 + r − δ. |

The worker's block carries the unemployment rate, the wage bill and mean wealth as moments.

## Equilibrium

`steady_state.jl` follows the paper's computational appendix. At each r the wage function is
iterated together with the values it is bargained against. A pass sweeps each block back once
with `backward!` at the current ω. Then, at each of 50 wealth nodes, it solves the first-order
condition of the Nash product `(W̃(w, a) − U(a))^γ·J̃(w, a)^(1−γ)` for w. A worker paid w holds
cash x = a + w, so `W̃(w, a)` is the worker's value at the start of the saving stage and `J̃(w, a)`
is y − w plus the firm block's value at the start of `follow`; both are read off the stages with
`V_start_buffer`. Last, ω moves a fifth of the way to the new wages. The VFI solver cannot be used
between bargains. J is the present value of future wages, so a bargain struck against fully solved
values overreacts to the last ω more than tenfold, and the iteration diverges.

Once ω has converged, `solve_steady_state_given_env!` gives the distribution. Free entry sets the
vacancy cost at ξ = λ_f·E[J(a′)]/(1 + r − δ), the expectation taken over the unemployed's
next-period wealth, which is read off the distribution leaving `returns`. Dividends are profits
less vacancy costs, and the equity price is d/(r − δ). The interest rate is bisected until savings
equal capital plus equity.

## Results

The paper's Shimer calibration, with a six-week period: β = 0.995, δ = 0.0125, α = 0.36, h = 1.4,
σ = 0.05, χ = 0.675, η = γ = 0.72, θ = 1, log utility, a borrowing limit of 0. The wealth grid has
400 log-spaced points on [0, 500].

```
ΣΛ                     = 1.000000
r − δ                  = 0.005012   (1/β − 1 = 0.005025)
vacancy cost ξ         = 0.7380
u, v                   = 0.0690, 0.0690   (σ/(σ + λ_w) = 0.0690)
capital k̄              = 104.83
equity p, dividend d   = 1.0175, 0.00510
mean wage              = 3.4451   (y = 3.5053 net of rent, h = 1.40)
lowest wage paid       = 3.3444   (mean/min 1.0301)
ω at a = 0, 5, 25, 100 = 3.3444, 3.4394, 3.4451, 3.4452
wealth below 25, share of employed / unemployed:
  bargained wage       = 0.1395 / 0.1510
  flat wage            = 0.2289 / 0.2401
```

The paper's Table 1 reports ξ = 0.7368, u = 6.90%, k̄ = 104.74, p = 1.02, d = 0.0051 and a mean
wage of 3.44. Rounded as the paper rounds them, u, p, d and the mean wage match, and ξ and k̄
are within 0.2%. The lowest wage, 3.344 at zero wealth,
is a little below the paper's 3.38, so the mean/min ratio is 1.030 against the paper's 1.018. The
paper bargains with cubic splines on 125 nodes, and this example uses linear interpolation on 50.

The interest rate sits just below 1/β − 1 + δ, and workers hold about thirty times the period's
wage. That is why they are well insured and the wage is nearly flat beyond the first few units of
wealth. Unemployment is σ/(σ + λ_w), as the flows require. The last two lines repeat the paper's
Figure 4. With the wage fixed at its mean, at the same r, there is no wage reward for saving, and
the share of workers holding less than 25 rises from about 14% to 23%. Bargained wages keep
workers out of the low-wealth region where they would be paid less.

## Run

```bash
julia --project=. examples/krusell_mukoyama_sahin/steady_state.jl
```

About 45 seconds. The bargain is unstable on a wealth grid too coarse to resolve the borrowing
limit, so the parameters refuse fewer than 50 wealth points.
