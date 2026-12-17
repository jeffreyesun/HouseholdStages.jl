# Prescott, Rogerson and Wallenius (2009): lifetime aggregate labor supply with endogenous workweek length

## Mechanism

A worker lives 25 two-year periods, from age 20. Each period it chooses its hours from a set of
levels and how much to save, with utility log c + α·log(1 − h). Earnings are w·e(age)·max(h − h̄, 0):
the first h̄ hours of a week earn nothing, so earnings rise more than proportionally with hours and
short workweeks are never worth working. Efficiency e(age) rises and then falls with age. While it
works, the worker adjusts the length of a long workweek to its efficiency; once efficiency has
fallen far enough it stops working altogether, in one step, and lives off its savings.

## Chain

```
choose ∘ budget ∘ savings ∘ age_up ∘ entry
```

| Stage | Library stage | Role |
|---|---|---|
| choose | `ArgmaxStage` on the hours axis | Chooses this period's hours; the reward is the utility of leisure, the same from every origin, so the choice is made afresh each period. Carries the moments by age and by hours. |
| budget | `WealthChangeStage` on wealth | Cash on hand (1 + r)·a + w·e(age)·max(h − h̄, 0). |
| savings | `ConsumptionSavingsStage` on wealth | Chooses next period's wealth; utility log c. |
| age_up | `AdvanceAgeStage` | Moves every cohort up one age; the oldest leave. |
| entry | `EntryStage` | Adds a cohort of mass 1/25 at age 20 with no wealth. |

The ages share one block, so the stationary cross-section of all ages is one call to the inner
solver; the value converges in 26 backward sweeps. The return is exogenous.

## Results

β = 0.96, r = 0.04, α = 1.5, h̄ = 0.15, hours levels 0 and 0.20 to 0.75 in steps of 0.05, 60 wealth
nodes:

```
  ΣΛ          = 1.000000
  mean wealth = 1.1568
  age   e(a)    P(work)  mean hours  hours | work
   20   1.000   1.000    0.500       0.500
   30   1.455   1.000    0.537       0.537
   40   1.649   1.000    0.600       0.600
   50   1.455   1.000    0.538       0.538
   52   1.377   0.994    0.507       0.511
   54   1.290   0.100    0.050       0.501
   56   1.197   0.035    0.016       0.450
   58   1.100   0.000    0.000       0.000
  hours chosen by workers (share of worker mass):
    h = 0.20 to 0.40  →  0.0000
    h = 0.45  →  0.0020
    h = 0.50  →  0.3719
    h = 0.55  →  0.3424
    h = 0.60  →  0.2837
    h = 0.65 to 0.75  →  0.0000
  last working age = 56
```

(Rows selected from the full printout of all 25 ages.) Workweeks are lumpy: no worker ever chooses
hours of 0.40 or fewer, and 99.8% of worker mass works between 0.50 and 0.60. The longest
workweek, 0.60 at the efficiency peak of ages 38 to 42, is an interior choice: levels up to 0.75
are offered and none is chosen. Retirement is abrupt: at 52 the worker still works a week of 0.51,
and by 54 participation has fallen from 99% to 10%,
the remainder being the share of the cohort the wealth grid places on a lower node. A worker of 20
works at efficiency 1.0 and a worker of 60 at the same efficiency does not: the old worker's wealth
covers what remains of its life.

Simplified relative to the paper: hours take thirteen levels rather than a continuum, there is no
uncertainty, and the return is exogenous rather than set by a production sector.

## Run

```
julia --project=. examples/prescott_rogerson_wallenius/steady_state.jl
```
