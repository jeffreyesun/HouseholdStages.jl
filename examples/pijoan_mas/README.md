# Pijoan-Mas (2006): Precautionary savings or working longer hours?

## Mechanism

An Aiyagari economy in which the household chooses its hours and its saving under uninsurable
productivity risk, with preferences separable in consumption and hours,
u(c) − v(h) with u(c) = c^{1−σ}/(1−σ) and v(h) = ψ·h^{1+1/φ}/(1+1/φ). The hours first-order
condition v′(h) = w·ε·u′(c) ties hours to consumption and so to wealth: wealthier households work
less, and a household short of wealth keeps working long hours after a bad productivity draw,
so hours insure alongside savings. Hours are a choice axis beside saving: the hours stage chooses
among levels and the savings stage behind it values each.

## Chain

```
shock ∘ choose ∘ budget ∘ savings
```

| Stage | Library stage | Role |
|---|---|---|
| shock | `MarkovStage` on the income axis | Three-state productivity risk. |
| choose | `ArgmaxStage` on the hours axis | Chooses hours from 13 levels in [0.05, 0.65]; the reward is −v(h), the same from every origin, so the choice is made afresh each period. |
| budget | `WealthChangeStage` on wealth | Cash on hand (1 + r)·a + w·ε·h. |
| savings | `ConsumptionSavingsStage` on wealth | Chooses next period's wealth; CRRA utility over consumption. |

The outer loop in steady_state.jl clears both factor markets by damped tâtonnement on the
capital-labour ratio κ = K/L, which sets both Cobb-Douglas prices.

## Results

β = 0.945, σ = 1.5, φ = 0.5, ψ = 20, α = 0.36, δ = 0.08, 100 wealth nodes:

```
  converged in 2 outer iterations
  κ = K/L      = 4.9847
  r            = 0.0488
  w            = 1.1411
  K            = 1.9473
  L            = 0.3905
  mean hours   = 0.3779
  ΣΛ           = 1.000000
  mean hours by wealth tercile (rows) and productivity ε (columns):
                 ε = 0.5   ε = 1.0   ε = 1.5
    poorest third  0.3812    0.4188    0.4610
    middle third   0.2965    0.3756    0.4396
    richest third  0.2493    0.3422    0.3907
```

The interest rate, 4.9%, sits below 1/β − 1 = 5.8%, the precautionary saving of the Aiyagari
economy. The table pairs hours with the wealth they are chosen on, read at the end of the hours
choice. Hours fall with wealth at every productivity: at ε = 0.5 the poorest third works 0.38 and
the richest third 0.25. Hours insure the poor: their hours at the low productivity are 83% of
their hours at the high one, against 64% for the richest third, so a bad draw cuts the earnings of
a poor household by less than the wage.

Simplified relative to the paper: hours take 13 levels rather than a continuum, productivity has
three states, and preferences use an isoelastic disutility of hours in place of the paper's
utility of leisure.

## Run

```
julia --project=. examples/pijoan_mas/steady_state.jl
```
