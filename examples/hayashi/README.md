# Tobin's q with constant returns — Hayashi (1982)

## Mechanism

A firm holding capital `k` earns operating profit `π·k` (constant returns) and each period
chooses next-period capital `k'`. Gross investment `i = k' − (1−δ)k` is bought or sold at the
price `p_k`, and installing it costs `(φ/2)·i²/k`, symmetric in `i` and homogeneous of degree one
in `(k, i)`. Under these conditions the value is linear in capital. `V` includes this period's
profit, so q is read off the discounted continuation `β·V`: marginal q (the slope of `β·V`)
equals average q (`β·V/k`), and both equal the first-order condition `q = p_k + φ·i/k`. The investment rate `i/k` is the same at every `k`, and capital grows at
`g = i/k − δ`. A stationary cross-section exists only at `g = 0`, so the profit rate `π` is set at
the value that makes `i/k = δ` optimal; every firm then holds its capital and any distribution of
`k` is stationary. The discount rate `r` is exogenous (partial equilibrium).

## Chain

```julia
profit ∘ invest
  = UtilityStage(π·k) ∘ (ArgmaxStage(:k) ∘ TimeDiscountingStage)
```

| Stage | Role |
|---|---|
| `UtilityStage` | Adds the operating profit `π·k`. |
| `ArgmaxStage` on `:k` | Picks `k'` on the capital grid; the reward `(; before, after)` is minus the purchase and installation cost `p_k·i + (φ/2)·i²/k` with `i = after − (1−δ)·before`. |
| `TimeDiscountingStage` | Discounts the continuation by `β = 1/(1+r)`. |

`moments_at_end` attaches `mean_k` and `mean_profit`.

## Results

Baseline `p_k = 1`, `φ = 2`, `δ = 0.10`, `r = 0.05`, giving `π = 0.17`; 80 capital points on
`[1, 10]`; the distribution starts from a hump centred at `k = 4`.

```
  ΣΛ (mass conserved)          = 1.00000000
  mean k, mean profit          = 4.0764, 0.6930
  average q  β·V/k   min/max   = 1.200000 / 1.200000
  marginal q β·ΔV/Δk min/max   = 1.200000 / 1.200000
  Tobin q  p_k + φ·δ           = 1.200000
  max |average − marginal q|   = 9.36e-10
  i/k from the FOC  min/max    = 0.100000 / 0.100000  (δ = 0.10, growth g = -4.6e-11)
  max |Λ − Λ_init| (k′ = k)    = 0.00e+00
```

Average q (`β·V/k`, the ex-dividend value per unit of installed capital) equals marginal q (the
finite-difference slope of `β·V` on the grid) at every grid point, and both equal `p_k + φ·δ`.
The investment rate read off the first-order condition is `δ` at every `k`, and the forward pass
leaves the initial hump exactly in place, so every firm chooses `k' = k`. The run takes about ten
seconds.

```
julia --project=. examples/hayashi/steady_state.jl
```
