# Dvorkin (2014), "Sectoral Shocks, Reallocation and Unemployment in Competitive Labor Markets"

## Mechanism

A risk-neutral worker who does not save is attached to one of three sectors and is either employed
there or unemployed. An employed worker loses its job at rate δ. Each period the worker draws
Gumbel tastes and chooses its next status: work in its own sector, be unemployed in its own sector,
or pay a switching cost C to be unemployed attached to another sector. Keeping a job costs nothing,
but starting work from unemployment costs κ, so a worker who loses its job stays unemployed for
some periods before taking work again. Work can start only in the sector a worker is attached to,
so every move between sectors passes through unemployment. When a sector's wage falls, its workers
leave through unemployment and take jobs in the other sectors, and aggregate unemployment rises
while they move. Sector wages and the shocks to them are the caller's.

## Chain

```julia
separate ∘ choose ∘ earn ∘ discount
```

over `status ∈ (:u_s1, :u_s2, :u_s3, :e_s1, :e_s2, :e_s3)`: unemployed attached to each sector,
then employed in each.

| Stage | Role |
|---|---|
| `MarkovStage` | Separation: an employed worker becomes unemployed in its own sector at rate δ. |
| `SectorSwitchingStage` (on `:status`) | Logit choice of the next status: C to attach to another sector, κ to start work from unemployment, an infinite cost to work outside the sector of origin. Carries the unemployment and employment moments. |
| `UtilityStage` | The sector wage from `env` when employed, the unemployment value b otherwise. |
| `TimeDiscountingStage` | Discounts by β. |

The driver solves the steady state at equal wages and at a permanently 15% lower wage in sector 1,
and follows the path between them with `solve_transition_given_env_path!`.

## Results

β = 0.95, b = 0.4, δ = 0.03, C = 2.0, κ = 2.0, ν = 0.5:

```
steady state at equal wages:   ΣΛ = 1.000000   unemployment = 0.0390   employment s1/s2/s3 = 0.3203 / 0.3203 / 0.3203

unemployment by separation rate:   δ = 0.00: 0.0165   δ = 0.03: 0.0390   δ = 0.10: 0.1156

steady state after a 15% fall in sector 1's wage:
                               ΣΛ = 1.000000   unemployment = 0.0379   employment s1/s2/s3 = 0.0002 / 0.4809 / 0.4809

period   unemployment   unemployed s1   employed s1    employed s2
     1         0.0650          0.0227        0.2938        0.3206
     2         0.0769          0.0257        0.2717        0.3257
     3         0.0811          0.0260        0.2521        0.3334
     5         0.0801          0.0237        0.2181        0.3509
    10         0.0685          0.0169        0.1526        0.3895
    20         0.0529          0.0083        0.0748        0.4361
    40         0.0415          0.0021        0.0181        0.4702
    80         0.0381          0.0002        0.0012        0.4803
   120         0.0379          0.0001        0.0002        0.4809
peak unemployment 0.0815 in period 4
```

Separation matters for unemployment: steady-state unemployment rises from 1.65% with no
separations to 3.90% at δ = 0.03 and 11.56% at δ = 0.10, because a separated worker takes several
periods to pay κ and return to work. After the shock, employment in sector 1 falls from 0.320 to
nearly zero and employment in each other sector rises from 0.320 to 0.481. The move runs through
unemployment: aggregate unemployment doubles, peaking at 8.15% in period 4, and returns to 3.79%
once the reallocation is complete. This is reallocation through unemployment, the property
Dvorkin's model is built around.

## Relative to the paper

Workers are identical and risk-neutral, with fixed wages and no sector-specific skills or
idiosyncratic productivity, so a permanent wage gap empties the hit sector almost completely
rather than only shrinking it. Job finding is the worker's logit choice against the re-employment
cost κ, not a matching process, and one switching cost C applies between every pair of sectors.
Wages are not determined in equilibrium.

## Run

```bash
julia --project=. examples/dvorkin/steady_state.jl
```
