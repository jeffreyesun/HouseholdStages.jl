# Burdett and Mortensen (1998) — wage differentials, employer size, and unemployment

## Mechanism

A worker sits on a rung of a wage ladder whose bottom rung is unemployment, paying the benefit `b`.
Each period an employed worker loses its job with probability `δ`; then every worker receives an
offer with probability `λ`, drawn from the offer distribution `F`, and chooses between its current
rung and the offered wage. Since value rises with the wage, the worker takes any offer above what it
has, so the employed climb the ladder until a separation drops them to the bottom. With the same
offer rate on and off the job the reservation wage of the unemployed is `b`. The offer distribution
is the caller's fixed point; here it is the closed form of the paper's equilibrium with identical
firms of productivity `p_y`, `F(w) = (1+κ)/κ · [1 − √((p_y − w)/(p_y − b))]` with
`κ = (1−δ)λ/δ`.

## Chain

```
UtilityStage(wage) ∘ TimeDiscountingStage(β) ∘ MarkovStage(:wage) ∘ MarkovStage(:offer) ∘ ArgmaxStage(:wage) ∘ ForgetfulSumStage(:offer)
```

| Stage | Role |
|---|---|
| `UtilityStage` | Flow income: the wage, or `b` at the bottom rung (risk neutral). |
| `TimeDiscountingStage` | Discounts the continuation by `β`. |
| `MarkovStage(:wage)` | Separation: every employed rung falls to the bottom with probability `δ`. |
| `MarkovStage(:offer)` | Grows the auxiliary `:offer` axis from (none) to (none, w_1 … w_N): no offer with probability `1−λ`, wage `w_k` with probability `λ·F_k`. |
| `ArgmaxStage(:wage)` | The worker keeps its rung or moves to the offered wage; every other move is ruled out. |
| `ForgetfulSumStage` | Collapses `:offer`. |

## Results

Baseline `β = 0.98`, `b = 0.40`, `p_y = 1`, `δ = 0.03`, `λ = 0.25`, 60 offer wages:

```
  ΣΛ                       = 1.00000000
  offer support            = [0.4049, 0.9878]
  unemployment             = 0.0826   (closed form 0.0826)
  mean offer               = 0.7755
  mean wage of employed    = 0.9334
  max |G_model − G_theory| = 2.15e-05
  G below F everywhere     = true
  value rises with the wage = true
```

The properties checked are the model's steady-state identities: unemployment equals
`δ(1−λ)/(λ + δ(1−λ))`, and the stationary earnings distribution of the employed matches
`G(w) = F(w)/(1 + κ(1 − F(w)))` to the solver's tolerance. Earnings first-order dominate offers
(mean wage 0.93 against a mean offer of 0.78) because workers climb the ladder.

Run, from `HouseholdStages/`:

```
julia --project=. examples/burdett_mortensen/steady_state.jl
```
