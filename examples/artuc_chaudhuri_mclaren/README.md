# Artuç, Chaudhuri and McLaren (2010), "Trade Shocks and Labor Adjustment: A Structural Empirical Approach"

## Mechanism

A risk-neutral worker who does not save earns its sector's wage, then draws an idiosyncratic
Gumbel taste for each sector and chooses where to work next period, paying a switching cost C to
leave its sector. Because the cost is large relative to the taste dispersion, only some workers
move each year, so labor reallocates gradually after a shock, and the option to move later is part
of every worker's value. Sector wages, and the trade shock that moves them, are the caller's: the
driver holds them fixed and follows the reallocation after a permanent 10% fall in the
manufacturing wage.

## Chain

```julia
earn ∘ switch ∘ discount
```

over `sector ∈ (:ag, :mfg, :svc)`. Backward it is ACM's Bellman equation
`U[i] = w[i] + ν·log Σ_j exp((β·U[j] − C[j,i])/ν)`.

| Stage | Role |
|---|---|
| `UtilityStage` | The current sector's wage, read from `env`. |
| `SectorSwitchingStage` | Logit choice of next period's sector at Gumbel scale ν, paying C to move. Carries `chosen_sector`, the mass in each sector after the choice. |
| `TimeDiscountingStage` | Discounts next period's value by β. |

The driver uses `solve_transition_given_env_path!` twice: one period from a unit mass in each
sector gives the year's sector transition matrix, a column per origin read off that period's
`chosen_sector`, and a 60-year path from the pre-shock distribution gives the reallocation.

## Results

β = 0.97, C = 6.0 and ν = 1.9 annual wages (near ACM's estimates):

```
equal wages:   ΣΛ = 1.000000   shares ag/mfg/svc = 0.3333 / 0.3333 / 0.3333
               gross switching = 0.0784 per year, net flow 0
mfg wage −10%: ΣΛ = 1.000000   shares ag/mfg/svc = 0.3950 / 0.2100 / 0.3950
               lifetime loss U[svc] − U[mfg] = 0.66 annual wages (3.33 if it could never leave)

manufacturing share: year 0 0.3333, 1 0.3167, 2 0.3023, 5 0.2698, 10 0.2390, 20 0.2168, 40 0.2103
half-life of the adjustment = 5 years
```

Gross flows run at about 8% a year with zero net flow, the adjustment to the shock is gradual
(half-life 5 years), and the option to leave later cuts a manufacturing worker's lifetime loss to a
fifth of the present value of the wage cut: the three properties ACM emphasise.

## Run

```bash
julia --project=. examples/artuc_chaudhuri_mclaren/steady_state.jl
```
