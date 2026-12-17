# Caliendo, Dvorkin and Parro (2019), "Trade and Labor Market Dynamics: General Equilibrium Analysis of the China Trade Shock"

## Mechanism

A worker who does not save is in one labor market, a region–sector pair in which non-employment
counts as a sector. It earns the log of the market's real wage (in non-employment, the log of a
home value), then draws a Gumbel taste for every market and chooses where to be next period,
paying a bilateral moving cost: τ_region to change region plus τ_sector to change sector. Moving
costs and the taste dispersion make labor adjust slowly, and a shock to one market spreads to
others through the workers who leave it. The trade equilibrium that sets wages is the caller's; the
driver stands in for it with a downward-sloping labor demand in each market, `w = A·L^(−α)`, and
follows a permanent 15% fall in region 1's manufacturing productivity.

## Chain

```julia
earn ∘ move ∘ discount
```

over `market ∈ (:r1_non, :r1_mfg, :r1_svc, :r2_non, …, :r3_svc)`: three regions by
non-employment, manufacturing and services. Backward it is CDP's value function
`v[nj] = log w[nj] + ν·log Σ_ik exp((β·v[ik] − τ[ik,nj])/ν)`.

| Stage | Role |
|---|---|
| `UtilityStage` | Log of the market's wage, read from `env`. |
| `MigrationStage` (on `:market`) | Logit choice of next period's market at scale ν, paying τ_region + τ_sector. |
| `TimeDiscountingStage` | Discounts by β. |

The steady state is a damped tâtonnement on employment by market. The transition iterates the
whole employment path: each pass computes the wage path the employment path implies and solves the
worker block along it with `solve_transition_given_env_path!`, until the path reproduces itself.

## Results

β = 0.96, α = 0.4, τ_region = 3.0, τ_sector = 1.0, ν = 0.6:

```
before: ΣΛ = 1.000000   population r1/r2/r3 = 0.4280 / 0.3029 / 0.2691   non-employment = 0.0925
        manufacturing r1/r2/r3 = 0.2403 / 0.1374 / 0.1103   mfg wage r1 = 2.2995
after : ΣΛ = 1.000000   population r1/r2/r3 = 0.3745 / 0.3312 / 0.2943   non-employment = 0.1045
        manufacturing r1/r2/r3 = 0.1830 / 0.1483 / 0.1191   mfg wage r1 = 2.1795

year   mfg r1    non-emp r1   pop r1    mfg r2    mfg wage r1
   1   0.2403   0.0387       0.4280    0.1374    1.9546
   2   0.2170   0.0447       0.4213    0.1389    2.0361
   3   0.2060   0.0465       0.4156    0.1400    2.0787
   5   0.1971   0.0461       0.4063    0.1418    2.1157
  10   0.1900   0.0428       0.3914    0.1448    2.1471
  20   0.1850   0.0399       0.3793    0.1473    2.1700
  60   0.1831   0.0388       0.3746    0.1483    2.1794
half-life of region 1's manufacturing adjustment = 2 years
```

Manufacturing employment in region 1 falls gradually, with a half-life of two years, while its wage
drops on impact and recovers as workers leave. Non-employment in region 1 rises for several years
and then falls back, because the cheapest exit from manufacturing is the change of sector within
the region. The region's population declines more slowly than its manufacturing employment, since
changing region costs more, and manufacturing employment in region 2 rises as some displaced
workers move there: the gradual, spatially spread adjustment that CDP find for the China shock.

## Run

```bash
julia --project=. examples/caliendo_dvorkin_parro/steady_state.jl
```
