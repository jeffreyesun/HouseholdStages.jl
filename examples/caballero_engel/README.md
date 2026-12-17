# Caballero and Engel (1999) — generalized (S,s) investment

## Mechanism

A firm with profit `z·k^α` and persistent productivity lets its capital depreciate and adjusts it in
lumps. Each period it draws a random fixed cost of adjusting. Whether it adjusts is a logit in the
value of adjusting, less the mean cost `F`, against the value of keeping its depreciated stock; the
logit scale `ε` is the dispersion of the cost. An adjuster buys or sells capital at price one to reach
its target, which depends on productivity alone. The probability of adjusting, the adjustment hazard,
therefore rises smoothly with the gap between a firm's capital and its target rather than jumping
from zero to one at the edge of an (S,s) band.

## Chain

```
shock ∘ earn ∘ depreciate ∘ reset ∘ decide ∘ invest ∘ discount
= MarkovStage(:z) ∘ UtilityStage ∘ WealthChangeStage(:k) ∘ MarkovStage(:adjust) ∘ LogitChoiceStage(:adjust) ∘ ArgmaxStage(:k) ∘ TimeDiscountingStage
```

on the layout `(k, z, adjust)` with `adjust ∈ {:keep, :adjust}`.

| Stage | Role |
|---|---|
| `MarkovStage` on `:z` | productivity shock, a Rouwenhorst AR(1) in logs |
| `UtilityStage` | the period's profit `z·k^α` |
| `WealthChangeStage` | depreciation `k ↦ (1−δ)·k`; the grid is geometric with two nodes per period's depreciation, so the stock lands on a node |
| `MarkovStage` on `:adjust` | every firm back to `:keep` |
| `LogitChoiceStage` | keep, or adjust at mean cost `F`, by a logit of scale `ε`: the adjustment hazard |
| `ArgmaxStage` | a keeper stays where it is; an adjuster moves its capital, paying `k′ − (1−δ)k` |
| `TimeDiscountingStage` | the discount factor `β` |

## Results

```
  ΣΛ = 1.000000, mean k = 13.386
  adjustment frequency = 0.306 a period
  hazard by gap  log(target) − log(k):
    [ -Inf, -0.40): hazard 0.629  (share of firms 0.059)
    [-0.40, -0.20): hazard 0.222  (share of firms 0.112)
    [-0.20, -0.05): hazard 0.130  (share of firms 0.069)
    [-0.05,  0.05): hazard 0.119  (share of firms 0.022)
    [ 0.05,  0.20): hazard 0.132  (share of firms 0.238)
    [ 0.20,  0.40): hazard 0.193  (share of firms 0.225)
    [ 0.40,  0.60): hazard 0.379  (share of firms 0.114)
    [ 0.60,  0.80): hazard 0.645  (share of firms 0.093)
    [ 0.80,   Inf): hazard 0.804  (share of firms 0.069)
```

A firm's target is the capital adjusters with its productivity choose, and its gap is the log of the
target less the log of its depreciated stock. Mass is conserved at one. The property checked is
Caballero and Engel's increasing hazard: the probability of adjusting is lowest near a zero gap and
rises smoothly with the gap in both directions, to 0.80 for firms more than 80% below target. Most
firms sit below target, because depreciation drifts every stock down between adjustments.

Relative to the paper: the fixed cost is logistic rather than an estimated distribution, there are no
aggregate shocks, and the aggregate dynamics the hazard implies are left to the caller.

```
julia --project=. examples/caballero_engel/steady_state.jl
```
