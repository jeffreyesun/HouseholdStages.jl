# Gaussian / variance rational inattention — savings + attention

An incomplete-markets savings household that **also chooses how precisely it tracks its next-period
wealth, at an information cost** — the Sims (2003) Gaussian rational-inattention reading. The
within-period problem is **four existing `HouseholdStages` stages, no bespoke household stage** —
the demonstration this example exists for (Part 3: literature household blocks expressible from the
library alone).

## Household block

In time order:

```
IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘ Attention
```

| stage | library stage | does |
|---|---|---|
| `IncomeShock` | `MarkovStage` | draw next income on the `:income` axis |
| `Receipt` | `IncomeStage` | `b ↦ (1+r) b + w·y` |
| `ConsumptionSavings` | `ConsumptionSavingsStage` | pick next wealth `b'`, `c = b_in − b'`, CRRA utility |
| `Attention` | `MeanPreservingSpreadStage` | pick the sd `θ ∈ (0, θ_max]` of the noise in where `b'` lands, at cost `λ·log(θ_max/θ)` |

`MeanPreservingSpreadStage` is the continuous variance/MPS primitive (`O(n_w)`, no θ-axis): per cell
it solves the smooth Gaussian-spread objective for `θ*` (internal scan + Newton), seats the per-cell
optimal `θ*(x)`, and pushes mass through the chosen mean-preserving spread.

The information cost is the Shannon mutual information of a Gaussian signal: tracking wealth to
within sd `θ`, against a prior sd `θ_max`, costs `λ` per nat. Perfect attention (`θ → 0`) costs
without bound and no attention (`θ = θ_max`) is free, so the chosen noise `θ*` rises with `λ`. A
household trades the loss from noise, which grows with the curvature of its continuation value,
against that cost.

## The borrowing constraint's floor

Noise that would carry wealth below the borrowing constraint is floored at it, so near the constraint
dispersion is partly a free put: at small `λ` the poorest choose more noise than the middle of the
wealth grid, and the floor adds to the wealth households carry beyond what they chose to save. A prior sd of
`θ_max = 0.1` keeps that addition to about 0.35% of mean income; the driver reports it.

## Equilibrium

Returns are **exogenous** (partial equilibrium), so there is no market to clear: the outer loop is a
single `solve_steady_state_given_env!`. The borrowing constraint (`b' ≥ 0`, the grid floor) plus
impatience (`β·(1+r) < 1`) give a stationary wealth distribution.

## Run

```julia
julia --project=. examples/rational_inattention/steady_state.jl
```

At the default `λ = 1e-4` the stationary distribution conserves mass and mean wealth is about 1.93,
of which the floor adds 0.0035. The cell-mean `θ*` is 0.026; the poorest tenth of the wealth grid
chooses 0.056 and the richest tenth 0.040. Mean chosen noise rises from 0.012 to 0.099 as `λ` rises
from `1e-5` to `1e-2`, reaching the prior sd, while the floor's addition stays below 0.004.
