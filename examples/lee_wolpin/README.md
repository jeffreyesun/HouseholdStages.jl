# Lee and Wolpin (2006): sector choice with sector-specific experience

## Mechanism

A risk-neutral worker who does not save lives 20 two-year periods. Each period it chooses home or
one of two sectors, goods `:G` and services `:S`, under Gumbel tastes. A period worked in a sector
adds to that sector's experience, raising the log wage there by γ_own = 0.08 and in the other
sector by γ_cross = 0.02; moving between the sectors costs C, entering one from home costs C_entry.
A young worker has little experience to lose and a long horizon over which to recoup a move, so
mobility is high early in life and falls with age. Each period a new cohort enters at home with no
experience, and the oldest retire. Sector wages are fixed; their determination is the caller's.

## Chain

```julia
switch ∘ earn ∘ gain_G ∘ gain_S ∘ discount ∘ age ∘ enter
```

over `(exp_G, exp_S, sector, age)`: experience `0:8` periods in each sector (8 absorbs),
`sector ∈ (:home, :G, :S)`, `age ∈ 1:20`.

| Stage | Role |
|---|---|
| `SectorSwitchingStage` | Logit choice of this period's sector: C between sectors, C_entry from home. Carries the sector-share moments and the by-age employment and earnings moments. |
| `UtilityStage` | The wage `w_s·exp(γ_own·own + γ_cross·other)`, or the home value b. |
| `MarkovStage` (`:exp_G`) | Adds a period of goods experience to goods workers. |
| `MarkovStage` (`:exp_S`) | Adds a period of services experience to services workers. |
| `TimeDiscountingStage` | Discounts by β. |
| `AdvanceAgeStage` | Ages every worker one period; the oldest retire with no continuation value. |
| `EntryStage` | A cohort of mass 1/20 enters at age 1, at home with no experience. |

Employment and earnings by age are the sector choice's by-age moments. Mobility by age comes from
one period of `solve_transition_given_env_path!` run from the stationary population of each age and
sector of origin.

## Results

β = 0.92, b = 0.9, C = 0.8, C_entry = 0.3, ν = 0.5:

```
ΣΛ = 1.000000   home / goods / services = 0.1071 / 0.4464 / 0.4464

age   mobility   employment   mean earnings
  2     0.0992       0.8354          1.0612
  4     0.0791       0.8659          1.1945
  6     0.0740       0.8859          1.3503
  8     0.0716       0.9002          1.5326
 10     0.0704       0.9090          1.7138
 14     0.0653       0.9164          1.8680
 18     0.0576       0.9183          1.9210
 20     0.0707       0.8907          1.9119
```

Mobility between goods and services falls with age, from 9.9% of workers per period at age 2 to
5.8% at age 18, while earnings rise with experience and flatten once it reaches its cap: the
declining age profile of mobility that Lee and Wolpin's sector-specific experience and mobility
costs produce. In the final period, with no future to protect, mobility ticks back up.

Relative to the paper: there is no schooling choice, no occupations within sectors, no wage or
preference shocks beyond the logit tastes, and no equilibrium wage determination, so the growth of
the service sector the paper explains is not produced here. The worker is risk-neutral and does not
save, experience is capped at 8 periods, and wages are fixed.

## Run

```bash
julia --project=. examples/lee_wolpin/steady_state.jl
```
