# Nakamura and Steinsson (2010) — monetary non-neutrality in a multisector menu cost model

## Mechanism

Firms in nine sectors set prices, one period being a month. Each month a firm's marginal cost `z`
moves, inflation erodes its relative price, and the firm chooses whether to keep its price or reset
it to any level. Resetting costs the sector's menu cost `F`, except that with the sector's
probability `α` the firm draws a free reset opportunity, so some price changes come at no cost.
Sectors differ in menu cost, cost-shock volatility and free-reset probability, so their frequencies
of price change are spread out and skewed: most expenditure sits in sectors that change prices
rarely, and a minority of sectors change them often. The free resets produce small price changes
beside the large ones a menu cost alone allows.

## Chain

```
MarkovStage(:z) ∘ MarkovStage(:price) ∘ UtilityStage(profit) ∘ MarkovStage(:free) ∘ ArgmaxStage(:price) ∘ ForgetfulSumStage(:free) ∘ TimeDiscountingStage(β)
```

on a layout `(:price, :z, :sector, :free)`. The sector is a permanent state axis: no stage moves
mass along it, and the profit, the free-reset draw and the reset reward read their sector's
parameters from the `sector` index.

| Stage | Role |
|---|---|
| `MarkovStage(:z)` | The marginal-cost shock, a Rouwenhorst AR(1); the axis carries state indices, so every sector shares one transition matrix and reads its own cost levels, scaled by its `σ_z`. |
| `MarkovStage(:price)` | Inflation erosion: a relative price moves down one grid step with probability `log(1+π)/δ`, so it erodes by `π` a month on average. |
| `UtilityStage` | Flow profit `D·(p^{1−ε} − z·p^{−ε})` at the sector's cost level. |
| `MarkovStage(:free)` | Grows the auxiliary `:free` axis from (costly) to (costly, free): a free reset opportunity with the sector's probability `α`, the transition matrix a closure of `sector`. |
| `ArgmaxStage(:price)` | Keep the price for nothing, or reset to any price at the sector's cost `F`, or at no cost with a free opportunity. |
| `ForgetfulSumStage` | Collapses `:free`. |
| `TimeDiscountingStage` | Discounts the continuation by `β = 1/(1+r)`. |

The reset leaf reports, by sector, the mass changing price, the mass changing at a free opportunity,
the summed size of the changes and the mass of changes below 5%, each an `at_start` moment reading
the chosen destination; the block reports each sector's mass and mean price, and the mass leaving it on
each price step.

## Relative to the paper

The nine sector types are illustrative, chosen so that the frequencies have the skew the paper
documents; they are not the paper's calibrated sectors, and the free-reset probability rises with
the frequency across them. Relative prices live on a grid with a step of 1 log point, so the
smallest possible price change is 1%, and a change below 5% is one of one to four steps. Monthly
inflation of 0.25% is a quarter of a step, so erosion is stochastic: a price moves down one step with
probability 0.25 and stays put otherwise, which matches the inflation rate on average but adds a
small amount of noise to relative prices. The paper's intermediate-input roundabout production is
absent, and the solve is partial equilibrium at a fixed inflation rate, so monetary non-neutrality
itself is not computed.

## Results

Baseline `ε = 4`, `ρ_z = 0.70`, `π = 3%` and `r = 4%` a year, price step `δ = 0.01`, `N_p = 80`,
`N_z = 5`:

```
  π = 0.00247 a month (3.0% a year), r = 0.00327 a month, price-grid step = 0.010
  ΣΛ                  = 1.00000000
  mass on the price grid's bottom and top steps = 0.00e+00, 0.00e+00
  sector  weight  F        σ_z    α     freq    free share  mean |Δp|  small share  mean price
  1       0.15    0.0500   0.030  0.020 0.0335  0.5333      0.0739     0.3217       1.3418
  2       0.13    0.0300   0.035  0.020 0.0391  0.4480      0.0638     0.3426       1.3418
  3       0.12    0.0120   0.040  0.025 0.0530  0.3975      0.0508     0.4620       1.3381
  4       0.11    0.0070   0.045  0.030 0.0879  0.2843      0.0555     0.3938       1.3376
  5       0.10    0.0040   0.050  0.040 0.1522  0.2159      0.0671     0.1721       1.3427
  6       0.10    0.0025   0.060  0.060 0.2783  0.1640      0.0685     0.2605       1.3413
  7       0.10    0.0015   0.070  0.080 0.4478  0.1183      0.0749     0.0669       1.3469
  8       0.10    0.0008   0.080  0.100 0.4551  0.1442      0.0846     0.0650       1.3482
  9       0.09    0.0004   0.100  0.120 0.4645  0.1678      0.1039     0.0763       1.3510
  mean frequency   = 0.2013
  median frequency = 0.0879
  mean |Δp| over all changes = 0.0796
  share of changes below 5%: 0.1447 with free resets, 0.0557 without
  frequency falls with the menu cost = true
```

The properties checked: the monthly frequency of price change falls with the sector's menu cost,
from 46% to 3%, and is skewed across sectors, so the expenditure-weighted mean frequency, 20%, is
more than twice the weighted median, 9%, close to the paper's; and the free resets raise the
share of price changes below 5% from 6%, in a second solve with every `α` set to zero, to 14%. The
mean absolute price change is 8%, and no mass reaches either edge of the price grid.

Run, from `HouseholdStages/`:

```
julia --project=. examples/nakamura_steinsson/steady_state.jl
```
