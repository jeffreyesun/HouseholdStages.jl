# Caballero, Engel and Haltiwanger (1997) — aggregate employment dynamics with adjustment hazards

## Mechanism

A plant holds employment `n` and draws an idiosyncratic productivity shock `z`. Each period it
chooses between keeping its workforce and adjusting it. Adjusting pays a fixed cost `F` plus a
random logit component of scale `ε`, and moves the plant to its best employment level; keeping
leaves `n` where it is. The probability of adjusting is a smooth function of the value of closing
the gap between actual employment and desired employment `n*(z) = (θz/w)^{1/(1−θ)}`: plants near
the target rarely adjust, plants far from it adjust with high probability. This increasing hazard
is what makes aggregate employment respond nonlinearly to shocks.

## Chain

```
MarkovStage(:z) ∘ UtilityStage(z·n^θ − w·n) ∘ LogitChoiceStage(:act; cost [0, F]) ∘ ArgmaxStage(:n) ∘ ForgetfulSumStage(:act) ∘ TimeDiscountingStage(β)
```

| Stage | Role |
|---|---|
| `MarkovStage` | Productivity `z` moves along a Rouwenhorst AR(1). |
| `UtilityStage` | Flow profit `z·n^θ − w·n`. |
| `LogitChoiceStage` | Grows the auxiliary `:act` axis from (keep) to (keep, adjust); adjusting costs `F`, the logit scale `ε` is the random part of the cost, and the share of mass sent to adjust is the hazard. |
| `ArgmaxStage` | On the adjust branch the plant moves to any employment level for free; on the keep branch every move but staying is ruled out. |
| `ForgetfulSumStage` | Collapses `:act` back to one level. |
| `TimeDiscountingStage` | Discounts the continuation by `β = 1/(1+r)`. |

The logit leaf carries two moments by `(n, z)`: the mass that adjusts and the mass facing the
choice. Their ratio is the hazard in each cell.

## Results

Baseline `θ = 0.64`, `w = 0.50`, `F = 0.20`, `ε = 0.05`, `r = 0.04`, `N_n = 60` log-spaced on
`[0.15, 13]`, `N_z = 7`:

```
  ΣΛ                   = 1.00000000
  mean n               = 2.3040
  mean profit          = 0.6509
  adjustment frequency = 0.1102
  hazard by |gap| (mass facing the choice in brackets):
    |gap| ∈ [0.0, 0.2): 0.0203  [0.425]
    |gap| ∈ [0.2, 0.4): 0.0796  [0.309]
    |gap| ∈ [0.4, 0.6): 0.1134  [0.135]
    |gap| ∈ [0.6, 0.8): 0.2636  [0.073]
    |gap| ∈ [0.8, 1.0): 0.6932  [0.039]
    |gap| ∈ [1.0, 1.2): 0.7058  [0.017]
  hazard rises with |gap| = true
```

The property checked is the increasing hazard: the adjustment probability climbs from 2% for
plants within 0.2 log points of their target to about 70% for plants a full log point away. About
11% of plants adjust in a given period.

Run, from `HouseholdStages/`:

```
julia --project=. examples/caballero_engel_haltiwanger/steady_state.jl
```
