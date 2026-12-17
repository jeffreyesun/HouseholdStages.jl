# Dotsey, King and Wolman (1999) — state-dependent pricing and the general equilibrium dynamics of money and output

## Mechanism

A monopolistically competitive firm posts a nominal price. Inflation `π` erodes its relative price
`p` by one grid step a period, and an idiosyncratic marginal-cost shock `z` moves its static optimum
`p*(z) = ε/(ε−1)·z`. Each period the firm draws a random menu cost and chooses between keeping its
price and resetting it to any level. The random cost is the logit noise of the keep-or-reset choice:
resetting costs `F` on average, with dispersion `ξ`. The probability of resetting is therefore a
smooth function of the value of moving the price, rising as the price drifts further from where the
firm would put it.

## Chain

```
MarkovStage(:z) ∘ MarkovStage(:price) ∘ UtilityStage(profit) ∘ LogitChoiceStage(:act; cost [0, F]) ∘ ArgmaxStage(:price) ∘ ForgetfulSumStage(:act) ∘ TimeDiscountingStage(β)
```

| Stage | Role |
|---|---|
| `MarkovStage(:z)` | Marginal cost `z` moves along a Rouwenhorst AR(1). |
| `MarkovStage(:price)` | Inflation erosion: every relative price slides down one grid step (the step is `log(1+π)`). |
| `UtilityStage` | Flow profit `D·(p^{1−ε} − z·p^{−ε})`. |
| `LogitChoiceStage` | Grows the auxiliary `:act` axis from (keep) to (keep, reset); resetting costs `F`, the logit scale `ξ` is the dispersion of the random menu cost, and the share sent to reset is the hazard. |
| `ArgmaxStage` | On the reset branch the firm moves to any price for free; on the keep branch every move but staying is ruled out. |
| `ForgetfulSumStage` | Collapses `:act`. |
| `TimeDiscountingStage` | Discounts the continuation by `β = 1/(1+r)`. |

The logit leaf carries the mass resetting and the mass facing the choice by `(price, z)`; their
ratio is the hazard in each cell. The profit leaf carries the mean price charged, mean profit and
mean marginal cost, so the markup is the price charged, eroded and before resets, over this
period's cost; the block's end carries the mean posted price, after resets.

## Results

Baseline `ε = 4`, `F = 0.025`, `ξ = 0.005`, `π = 0.03`, `r = 0.04`, `N_p = 30`, `N_z = 5`:

```
  ΣΛ                        = 1.00000000
  mean relative price       = 1.3534
  mean posted price         = 1.3940
  mean markup (p̄ / z̄)       = 1.3502  (static 1.3333)
  mean profit               = 0.1050
  frequency of price change = 0.1656
  reset hazard by gap log p − log p* (mass facing the choice in brackets):
    [-0.24, -0.18): 0.9991  [0.001]
    [-0.18, -0.12): 0.9546  [0.021]
    [-0.12, -0.06): 0.6247  [0.129]
    [-0.06, +0.00): 0.1980  [0.263]
    [+0.00, +0.06): 0.0300  [0.309]
    [+0.06, +0.12): 0.0081  [0.238]
    [+0.12, +0.18): 0.0094  [0.036]
    [+0.18, +0.24): 0.0843  [0.003]
  lowest hazard at gap [+0.06, +0.12): resets land above the static optimum
  hazard rises as the price erodes below it = true
```

The property checked is the state-dependent hazard: the probability of resetting climbs from under
1% near the reset target to 62% for prices 6–12% below the static optimum and to nearly one beyond.
Under inflation firms reset above the static optimum, so the hazard is lowest at a positive gap and
rises again for the few prices pushed far above target by a fall in cost. About 17% of firms change
price each period.

Run, from `HouseholdStages/`:

```
julia --project=. examples/dotsey_king_wolman/steady_state.jl
```
