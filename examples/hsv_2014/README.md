# Heathcote, Storesletten and Violante (2014): Consumption and labor supply with partial insurance

## Mechanism

A household's log wage is α + ε. The permanent component α follows a random walk and cannot be
insured; the component ε is drawn afresh each period and is fully insured. Full insurance is read
as a family that pools the earnings of members drawing different ε: with utility
log c − ψ·h^{1+1/φ}/(1+1/φ), the first-order conditions fix the shape of the hours schedule across
draws, h(ε) = H·e^{φε}, so the household chooses one level H, receives pooled earnings
w·e^α·H·E[e^{(1+φ)ε}], and saves. Households die at rate δ and are replaced by newborns at α = 0
with no wealth, which gives the random walk a stationary cross-section; annuities pay survivors the
wealth of the dead. Under log utility the paper predicts that consumption moves one for one with
the uninsurable α and hours not at all, while hours move with the Frisch elasticity in the insurable
ε and consumption not at all.

## Chain

```
permanent ∘ choose ∘ receipt ∘ savings ∘ exit ∘ entry
```

| Stage | Library stage | Role |
|---|---|---|
| permanent | `MarkovStage` on the α axis | Random walk: a step of ±0.12 with probability σ²_α/(2·0.12²) each way, reflected at the grid's edges. |
| choose | `ArgmaxStage` on the hours axis | Chooses the schedule level H; the reward is the schedule's expected disutility, the same from every origin. Carries hours and mass by α. |
| receipt | `WealthChangeStage` on wealth | Cash on hand (1 + r)/(1 − δ)·a + w·e^α·H·E[e^{(1+φ)ε}]. |
| savings | `ConsumptionSavingsStage` on wealth | Chooses next period's wealth; utility log c. Carries consumption by α. |
| exit | `ExogenousExit` | Survival 1 − δ. |
| entry | `EntryStage` | Adds mass δ of newborns at α = 0 with no wealth. |

Prices are exogenous, so the steady state is one call to the inner solver.

## Results

β = 0.96, r = 0.02, δ = 0.03, φ = 0.5, σ²_α = 0.0065, var ε = 0.168, 33 α nodes, 16 levels of H,
50 wealth nodes:

```
  ΣΛ                      = 1.000000
  var α (cross-section)   = 0.2049   (σ²_α(1−δ)/δ = 0.2102)
  mean wealth             = 0.0105
  mean hours level H      = 0.3598
  ∂ log c / ∂α            = 1.0112
  ∂ log H / ∂α            = 0.0124
  hours by insurable draw at the mean level, h(ε) = H·e^{φε}; consumption does not depend on ε:
    ε = -0.71  →  h = 0.2523
    ε = +0.00  →  h = 0.3598
    ε = +0.71  →  h = 0.5132
```

Deaths keep the cross-sectional variance of α at 0.205, close to the σ²_α(1−δ)/δ = 0.210 of an
unbounded walk read at the block's end, where newborns enter at α = 0 and have taken no step. Across the uninsurable component, log consumption moves one for one (slope 1.01)
and hours barely move (slope 0.01), as log utility makes the income and substitution effects of a
permanent wage change cancel; these two slopes are the run's test of the paper's prediction.
Across the insurable component the prediction holds by construction rather than as a result: the
schedule h(ε) = H·e^{φε} is solved analytically and ε is not a state, so the hours printed above
are that closed form at the mean level and consumption cannot depend on ε. Households hold almost
no wealth: permanent shocks give little reason to save and β(1 + r) < 1, the near-autarky of the
paper's closed form.

Simplified relative to the paper: the insurable component is iid with three values rather than
persistent, insurance is the family's pooling of earnings rather than a market in state-contingent
claims, the random walk lives on a bounded grid, hours levels sit on a grid, there is no
progressive tax, and prices are exogenous.

## Run

```
julia --project=. examples/hsv_2014/steady_state.jl
```
