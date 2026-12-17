# Lise (2013) — on-the-job search and precautionary savings

## Mechanism

A risk-averse worker holds wealth `a` in a riskless bond and sits on a rung of a wage ladder whose
bottom rung is unemployment, paying the benefit `b`. Each period an employed worker loses its job
with probability `δ`; then the worker receives an offer, with probability `λ0` if unemployed and
`λ1` if employed, drawn from the offer distribution `F`, and chooses between its current rung and the
offered wage; then it receives `(1+r)·a + wage` and chooses consumption and next-period wealth
`a' ≥ 0`. A worker high on the ladder has the most to lose from a separation and saves against it,
so wealth and wages grow together. A richer unemployed worker can afford to wait, so its
reservation wage is higher. The offer distribution is the caller's: a log-normal on the offer grid.

## Chain

```
MarkovStage(:wage) ∘ MarkovStage(:offer) ∘ ArgmaxStage(:wage) ∘ ForgetfulSumStage(:offer) ∘ WealthChangeStage ∘ ConsumptionSavingsStage
```

| Stage | Role |
|---|---|
| `MarkovStage(:wage)` | Separation: every employed rung falls to the bottom with probability `δ`. |
| `MarkovStage(:offer)` | Grows the auxiliary `:offer` axis from (none) to (none, w_1 … w_N); the offer probability is `λ0` at the bottom rung and `λ1` above it. |
| `ArgmaxStage(:wage)` | The worker keeps its rung or moves to the offered wage; every other move is ruled out. |
| `ForgetfulSumStage` | Collapses `:offer`. |
| `WealthChangeStage` | Cash on hand `(1+r)·a + wage`. |
| `ConsumptionSavingsStage` | CRRA consumption and next-period wealth on a log-spaced grid with `a' ≥ 0`. |

## Results

Baseline `β = 0.95`, `σ = 2`, `r = 0.03`, `b = 0.40`, `δ = 0.05`, `λ0 = 0.40`, `λ1 = 0.15`, offers
log-normal (median 0.9, log-scale 0.35) on 25 wages in `[0.45, 2]`, 50 wealth points on `[0, 30]`:

```
  ΣΛ                  = 1.00000000
  unemployment        = 0.0935
  mean wealth         = 2.2442
  mean wealth: unemployed 1.3981; employed by wage tercile [0.9533, 1.7764, 3.9184]
  reservation wage of the unemployed by wealth:
    a =   0.00: 0.5792
    a =   1.02: 0.7083
    a =   3.06: 0.7729
    a =  10.62: 0.7729
    a =  25.95: 0.8375
  wealth rises with the wage tercile   = true
  reservation wage rises with wealth   = true  (a ≤ 13.34, 99.9% of mass)
```

The properties checked: mean wealth rises across the wage terciles of the employed, fourfold from
the bottom to the top tercile, and the reservation wage of the unemployed, read off the seated
`ArgmaxStage` policy, rises with wealth over the range holding 99.9% of the mass.

Run, from `HouseholdStages/`:

```
julia --project=. examples/lise/steady_state.jl
```
