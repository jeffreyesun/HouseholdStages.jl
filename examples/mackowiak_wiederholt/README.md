# Maćkowiak–Wiederholt (2009, 2015) — single-margin attention

A savings household that allocates **finite attention to its idiosyncratic state** while an
**aggregate condition** evolves exogenously — the single-margin reading of Maćkowiak & Wiederholt
(2009, AER, "Optimal Sticky Prices under Rational Inattention"; 2015, REStud, "Business Cycle
Dynamics under Rational Inattention"). The within-period problem is **five existing `HouseholdStages`
stages, no bespoke household stage** (Part 3: literature household blocks expressible from the library
alone).

## Household block

In time order:

```
AggShock ∘ IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘ Attention
```

| stage | library stage | does |
|---|---|---|
| `AggShock` | `MarkovStage` | evolve the aggregate productivity state on `:z` |
| `IncomeShock` | `MarkovStage` | draw next idiosyncratic income on `:income` |
| `Receipt` | `WealthChangeStage` | `b ↦ (1+r)·b + w·z·y` (aggregate `z` scales the wage) |
| `ConsumptionSavings` | `ConsumptionSavingsStage` | pick next wealth `b'`, `c = b_in − b'`, CRRA |
| `Attention` | `MeanPreservingSpreadStage` | pick the sd `θ ∈ (0, θ_max]` of the noise in where `b'` lands, at cost `λ·log(θ_max/θ)` |

The agent's one attention margin is precision about its own carried wealth state. Its cost is the
Shannon mutual information of a Gaussian signal: tracking wealth to within sd `θ`, against a prior sd
`θ_max`, costs `λ` per nat. Perfect attention (`θ → 0`) costs without bound and no attention
(`θ = θ_max`) is free, so the chosen noise `θ*` rises with `λ`.

## What is faithful, and what is the gap

The genuine Maćkowiak–Wiederholt mechanism is the **allocation of a finite attention capacity across
multiple signals** — aggregate vs idiosyncratic — coupling their precisions through **one** budget
constraint. That **coupled multi-signal attention budget** is not built: a single Shannon constraint over several precisions is **not one
univariate streaming stage**. Each per-axis `MeanPreservingSpreadStage` optimises its own `θ`
independently — there is no shared-budget coupler in the per-axis vocabulary that ties the
precision spent on `z` to the precision spent on the idiosyncratic state. Expressing it would need a
coupled-constraint generalisation the library does not offer.

What **is** faithful, and what this example builds, is the **single-margin household**: one attention
choice (here, to the idiosyncratic wealth state), priced at its mutual information, with the aggregate condition `z`
entering exogenously through an ordinary `MarkovStage`. This is the per-axis part of the MW
model; the budget coupling two attention choices is not built. The rise of `θ*` with `λ` below is the genuine MW
comparative static — just realised on one margin rather than split across a joint budget.

## The borrowing constraint's floor

A household trades the loss from noise, which grows with the curvature of its continuation value,
against the information cost. Noise that would carry wealth below the borrowing constraint is floored
at it, so near the constraint dispersion is partly a free put: at small `λ` the poorest choose more
noise than the middle of the wealth grid, and the floor adds to the wealth households carry beyond
what they chose to save. A prior sd of `θ_max = 0.1` keeps that addition to about 0.3% of mean
income; the driver reports it.

## What the run shows

`julia --project=. examples/mackowiak_wiederholt/steady_state.jl`:

- **The steady state.** At the default `λ = 1e-4` the stationary distribution conserves mass and mean
  wealth is about 1.97, of which the floor adds 0.0032. The cell-mean `θ*` is 0.025; the poorest
  tenth of the wealth grid chooses 0.056 and the richest tenth 0.037.
- **The RI comparative static.** Mean chosen noise rises from 0.012 to 0.099 as `λ` rises from
  `1e-5` to `1e-2`, reaching the prior sd, while the floor's addition stays below 0.004.

Returns are exogenous (partial equilibrium): no market clears, so the outer loop is a single
`solve_steady_state_given_env!`. The borrowing constraint plus impatience (`β·(1+r) < 1`) deliver a
stationary distribution.

## Literature

Maćkowiak & Wiederholt (2009, AER); Maćkowiak & Wiederholt (2015, REStud); Sims (2003, JME),
"Implications of Rational Inattention." The continuous-precision (mutual-information/`MeanPreservingSpreadStage`)
sibling of the discrete-posterior (entropy/`LogitChoiceStage`) RI in `examples/discrete_ri`.
