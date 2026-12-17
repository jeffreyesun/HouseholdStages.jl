# Life-cycle / OLG consumption-savings — finite horizon

A finite-horizon life-cycle household à la **Gourinchas–Parker (2002)** and
**Cocco–Gomes–Maenhout (2005)**: an `N`-period household that saves against a
hump-shaped deterministic earnings profile and persistent income risk, with no
bequest. The household block is **one existing library chain** carrying age as a
state, with **no bespoke household stage** (Part 3: literature household blocks
expressible from the library alone).

## Household block

The block is a `∘`-chain of existing stages over the `(wealth, income, age)`
layout:

```
IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘ AdvanceAgeStage ∘ EntryStage
```

| stage | library stage | does |
|---|---|---|
| `IncomeShock` | `MarkovStage(:income)` | persistent earnings risk on the `:income` axis |
| `Receipt` | `WealthChangeStage` | `b ↦ (1+r)·b + y(age)·ε` (cash-on-hand; `y(age)` is the hump) |
| `ConsumptionSavings` | `ConsumptionSavingsStage` | pick next wealth `b'`, `c = x − b'`, CRRA utility |
| `AdvanceAgeStage` | `AdvanceAgeStage` | ages every household; the oldest cohort leaves the population |
| `EntryStage` | `EntryStage` | injects the newborn cohort at age 1: zero wealth, ergodic income, mass one |

## The stationary solve is the finite-horizon solve

A life-cycle model is not a single-agent steady state, but a block that carries
age as a state reaches the life cycle as its stationary distribution. One unit
cohort sits at each age, `AdvanceAgeStage` moves every household up one age, and
`EntryStage` replaces the cohort that leaves at the top with newborns. The
block's fixed point therefore does both halves of the finite-horizon solve at
once: `V` is the backward induction (death at the top of the age axis ends the
recursion with zero continuation), and `Λ` is the forward cohort simulation,
`Λ[:, :, a]` being the age-`a` distribution of a unit cohort.

`steady_state.jl` calls the exported `solve_steady_state_given_env!`. The driver
reads the age profile off the block's `at_start` moment `mean_wealth` (kept `by
= :age`) and the seated per-age savings policies off the block's `b_next`
policy.

## Equilibrium

**Partial equilibrium** (the standard GP/CGM setup): the real rate `r` and the
age-earnings profile `y(age)` are exogenous, so there is no market to clear. The
"solve" is the block's stationary `V`/`Λ` above.

## Run

```julia
julia --project=. examples/life_cycle/steady_state.jl
```

Reports per-age cohort mass (conserved at 1.0), cross-sectional mean wealth, and
the wealth profile. With the default calibration the profile is the textbook
**life-cycle hump**: zero wealth at birth, accumulation through working life,
a peak just after retirement, and decumulation thereafter.
