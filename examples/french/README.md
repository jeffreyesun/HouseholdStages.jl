# French (2005) — retirement, saving, health and survival risk

## Mechanism

Workers aged 51 to 90 choose each year whether to keep working and how much to save. Health is good
or bad and persistent; bad health lowers the wage, raises the disutility of work, and lowers the
chance of surviving to the next year. Social Security can be claimed from 62; before 65 the
earnings test withholds half the benefit of anyone still working, and from 65 it is paid in full.
Leaving work is final and no one works past 70. A consumption floor stands in for means-tested
transfers. The stationary cross-section of all cohorts, at a fixed interest rate, shows when and why
people retire.

## Chain

```
health ∘ participation ∘ receipt ∘ savings ∘ death ∘ aging ∘ birth
= MarkovStage ∘ ArgmaxStage(:work) ∘ WealthChangeStage ∘ ConsumptionSavingsStage ∘ ExogenousExit ∘ AdvanceAgeStage ∘ EntryStage
```

on the layout `(wealth, health, work, exiting, age)`.

| Stage | Role |
|---|---|
| `MarkovStage` | the year's health draw on `:health` |
| `ArgmaxStage` | work or not on `:work`; the reward matrix at each (health, age) charges the disutility of work and rules out returning to work and working past 70 |
| `WealthChangeStage` | cash on hand `(1+r)·a + wage(health, age)·work + SS(work, age)`, floored at `c_floor` |
| `ConsumptionSavingsStage` | next-period assets, CRRA utility in consumption |
| `ExogenousExit` | survival `s(health, age)`, no bequest |
| `AdvanceAgeStage` | every cohort moves up one age; the oldest leave |
| `EntryStage` | 51-year-olds at assets `a_init`, working, in the stationary health distribution, scaled by life expectancy so the population is one |

## Results

```
  ΣΛ = 1.000000 (population normalised to one)
  survivors of a cohort: 51 → 70 → 90 = 1.000 → 0.664 → 0.236
  participation by age (all / good health / bad health):
    51: 1.000 / 1.000 / 1.000
    60: 1.000 / 1.000 / 1.000
    61: 0.997 / 1.000 / 0.981
    62: 0.863 / 0.999 / 0.135
    63: 0.817 / 0.958 / 0.061
    64: 0.774 / 0.911 / 0.036
    65: 0.739 / 0.872 / 0.030
    66: 0.643 / 0.761 / 0.012
    68: 0.048 / 0.056 / 0.000
    70: 0.000 / 0.001 / 0.000
  exits at 62 (share of the workforce leaving): 0.134 with the earnings test, 0.008 without
  participation at 64: 0.774 with the earnings test, 0.836 without
  median retirement age: good health 67, bad health 62
  mean assets: 51 = 2.933, 62 = 3.604, 70 = 4.023, 85 = 0.675 (peak at 67)
```

Mass is conserved at one. Participation falls with age; those in bad health retire five years before
those in good health; and the earnings test concentrates exits at 62, where claiming first pays: 13%
of the workforce leaves at 62 with the test against under 1% without it. Assets rise until
retirement and are run down afterwards.

Relative to the paper: participation is a work/no-work choice rather than a choice of hours, the
disutility of work is additive rather than nonseparable in consumption and leisure, retirement is
absorbing, the benefit does not depend on the earnings history or claiming age, and there is no
bequest motive or employer pension.

```
julia --project=. examples/french/steady_state.jl
```
