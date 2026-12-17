# Shavell and Weiss (1979), "The Optimal Payment of Unemployment Insurance Benefits over Time"

## Mechanism

A risk-averse worker who cannot save loses its job at rate δ. While unemployed it chooses a
job-finding probability at a convex utility cost of search effort, and it draws a benefit that
depends on how many periods the spell has lasted. A generous benefit insures consumption but
weakens the incentive to search; a benefit that falls over the spell restores the incentive late
in the spell while keeping insurance early. The benefit path is the caller's: the driver compares a
flat path with paths that decline at different rates, each scaled so that steady-state benefit
spending equals the flat path's, and reads off the value of a newly unemployed worker.

## Chain

```julia
search_and_match ∘ income ∘ spell_clock_stage ∘ discount
```

over `(spell, emp)`, `spell ∈ 1:12` (the last level absorbs), `emp ∈ (:unemp, :emp)`.

| Stage | Role |
|---|---|
| `SearchMatchingStage` | The employed separate at rate δ; the unemployed choose a job-finding probability at a convex search cost. |
| `UtilityStage` | Flow utility `u(w)` when employed, `u(b[spell])` when unemployed; the path `b` is read from `env`. Carries the unemployment, spell and spending moments. |
| `MarkovStage` | The spell clock on `:spell`: resets to 1 in a job, advances one period in unemployment. |
| `TimeDiscountingStage` | Discounts the continuation by β. |

## Results

Flat path `b = 0.5`, wage 1, σ = 2, β = 0.96, δ = 0.05:

```
ΣΛ = 1.000000   unemployment = 0.1043   mean spell = 3.28   spending = 0.0521
p* by spell = 0.300 at every spell length
```

Paths `b[d] = level·exp(−decline·(d−1))` at the flat path's spending:

```
decline   level    b[1]→b[end]      unemp   spell   p*[1]→p*[end]   V(new unemp)
 0.00    0.5000   0.500→0.500    0.1043   3.282   0.300→0.300     -32.93319
 0.05    0.5795   0.580→0.334    0.0981   2.845   0.285→0.434     -32.52524
 0.10    0.6487   0.649→0.216    0.0928   2.588   0.279→0.564     -32.37034
 0.20    0.7712   0.771→0.085    0.0841   2.277   0.279→0.809     -32.36566
 0.40    0.9793   0.979→0.012    0.0713   1.940   0.295→1.000     -32.79057
```

Under a flat path the job-finding probability is the same at every spell length; under a
declining path it rises over the spell. At equal spending the value of a newly unemployed worker
is highest at an interior rate of decline (about 0.1 to 0.2 per period) and below it under the flat
path: the optimal benefit path declines over the spell, the Shavell–Weiss result.

Relative to the paper: Shavell and Weiss study a single spell and hold fixed the expected present
value of benefits paid to a newly unemployed worker. Here workers cycle between jobs and
unemployment, and the budget held fixed is steady-state benefit spending per period, with the
unemployment rate endogenous to the path, so the spending a path saves through shorter spells
includes the inflow from future separations. The comparison is a defensible planner's budget, but
not the paper's. Search effort is a job-finding probability
at the `SearchMatchingStage` cost, the spell clock stops at 12 periods, and the paths are
one-parameter exponential declines.

## Run

```bash
julia --project=. examples/shavell_weiss/steady_state.jl
```
