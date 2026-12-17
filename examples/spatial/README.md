# Spatial Aiyagari — two locations with migration

The smallest spatial extension of the Aiyagari household block.
Exercises:

- A `categorical` axis with symbol-valued levels (`[:home, :abroad]`).
- The dedicated `MigrationStage` acting on that location axis
  (cost matrix + Gumbel scale ε — no user closure for the cost).
- The L03/L04 three-stage savings decomposition sitting underneath
  the migration stage.
- **Per-location moments via integrand dep closures** that declare
  the `location` axis (`(; location, wealth) -> …`).
- Outer-loop market clearing on the capital and labour at each
  location, `(K_home, K_abroad, L_home, L_abroad)`.

## The chain

```
IncomeShock ∘ MigrationStage ∘ IncomeReceipt ∘ ConsumptionSavingsStage
```

Four stages. The income shock resolves first; households then choose
a destination (logit-smoothed with a symmetric migration cost);
location-specific prices flow through `IncomeReceipt` (the
deterministic `b ↦ (1 + r_loc) b + w_loc y`); finally
`ConsumptionSavingsStage` picks next-period wealth on the grid.

```julia
function spatial_household(p = params)
    layout = GriddedLayout(
        :wealth   => GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log),
        :income   => Discrete(p.y_grid),
        :location => Discrete([:home, :abroad]),
    )

    shock   = MarkovStage(layout; axis = :income, transition_matrix = p.P_y)
    move    = MigrationStage(layout;
        axis           = :location,
        migration_cost = [0.0              p.migration_cost;
                          p.migration_cost 0.0],
        ε              = p.ε_logit,
    )
    receipt = WealthChangeStage(layout;
        wealth_post = function (; location, wealth, income, env)
            r_loc = location == :home ? env.r_home : env.r_abroad
            w_loc = location == :home ? env.w_home : env.w_abroad
            return (1 + r_loc) * wealth + w_loc * income
        end,
        axis = :wealth,
    )
    receipt = with_moments(receipt;
        K_home   = at_start((; location, wealth) -> location == :home   ? wealth : 0.0),
        K_abroad = at_start((; location, wealth) -> location == :abroad ? wealth : 0.0),
        L_home   = at_start((; location, income) -> location == :home   ? income : 0.0),
        L_abroad = at_start((; location, income) -> location == :abroad ? income : 0.0),
    )
    savings = ConsumptionSavingsStage(layout;
        β               = p.β,
        utility         = (cell, c; env) -> u_crra(c, Val(p.σ)),
        axis            = :wealth,
    )

    hh = shock ∘ move ∘ receipt ∘ savings
    return moments_at_end(hh;
        pop_home   = (; location) -> location == :home   ? 1.0 : 0.0,
        pop_abroad = (; location) -> location == :abroad ? 1.0 : 0.0,
    )
end
```

## The `MigrationStage`

```julia
MigrationStage(layout;
    axis           = :location,
    migration_cost = [0.0 0.5; 0.5 0.0],   # (n_dest, n_origin)
    ε              = 5.0,                   # Gumbel scale (or FromEnv(:key))
)
```

`migration_cost[j, i]` is the cost of moving from location `i` to
`j` — destination by origin, the orientation every user-facing matrix here
carries (diagonal is zero — staying put is free). `ε` is the Gumbel
taste-shock scale; the kernel computes

```
π(j | i, s) ∝ exp((-C[j, i] + V_end[j, s]) / ε)
```

and backward yields the log-sum-exp value at each cell. The cost
matrix is stored on the Spec; a per-destination payoff shifter (an amenity, say)
is expressed as a `UtilityStage` composed before the logit
(`LogitChoiceStage ∘ UtilityStage(u)`), not as a stage field. No user closure for
the cost; shape is checked at construction; the cost matrix flows through
`with_eltype` as shared static data for ForwardDiff lifts.

## Per-location moments via integrand closures

`at_start` and `at_end` accept integrand dep closures that
declare the axes they read — which is how per-location capital is computed
without a dedicated "per-axis" moment-spec kwarg:

```julia
K_home = at_start((; location, wealth) -> location == :home ? wealth : 0.0)
```

Capital and labour are paired with the distribution entering the receipt:
the wealth that earns `r_home` is the wealth held at home after this
period's move, and the labour `w_home` pays is the efficiency units `income`
located there.

Six moments total: `K_home`, `K_abroad`, `L_home`, `L_abroad`, `pop_home`,
`pop_abroad`.

## Outer loop

Damped Picard on the factors at each location:

```julia
pr = spatial_prices(K_home, K_abroad, L_home, L_abroad, p)
env = (; K_home, K_abroad, L_home, L_abroad,
         pr.r_home, pr.w_home, pr.r_abroad, pr.w_abroad)
res = solve_steady_state_given_env!(hh, env; V_init = V, Λ_init = Λ)
m   = res.moments

K_home   = (1 - d) * K_home   + d * m.K_home
K_abroad = (1 - d) * K_abroad + d * m.K_abroad
L_home   = (1 - d) * L_home   + d * m.L_home
L_abroad = (1 - d) * L_abroad + d * m.L_abroad
```

The library handles the inner work at each guess; the consumer rolls the
damped Picard.

## Calibration

`A_home = A_abroad = 1.0` (symmetric baseline) and `ε_logit = 5.0`.
The high ε keeps the migration choice close to uniform conditional on
the migration cost — the household chain stays well-behaved under
mass-redistribution from migration. Lowering ε makes the chain more
responsive to small price gradients (economically richer,
computationally harder).

**Asymmetric calibrations need extra care.** A non-zero productivity
gradient produces strong migration-driven oscillations under damped
Picard: when one location has slightly higher prices, mass flows
there, depressing prices; mass then flows back. Period-3 orbits
appeared in early experiments at `A_home / A_abroad = 1.05 / 0.95`
even with `damping = 0.1`. Anderson acceleration or Newton on the
residual would converge in those regimes; this example stays in the
symmetric regime for simplicity.

## Result

```
K_home    = K_abroad     = 2.8294
K_total                  = 5.6588
L_home    = L_abroad     = 0.5000
pop_home  = pop_abroad   = 0.5000
r_home / r_abroad         = 3.87 %
w_home / w_abroad         = 1.1944
```

in 3 outer iterations (`damping = 0.1`, `tol = 0.25`).

The total capital `K_home + K_abroad = 5.66` is slightly below the
single-location Aiyagari `K = 5.69` at this calibration. Symmetric
productivity puts half the labour, `0.5`, in each location, so each
market clears like a half-population Aiyagari, but
migration-induced mass mixing each period keeps the ergodic wealth
distribution slightly less concentrated near the borrowing
constraint than the single-location problem.

## Run

```bash
julia --project=. examples/spatial/steady_state.jl
```

About 10 seconds at `N_w = 400` (3 outer iterations × per-iteration
chain solve on a 400 × 3 × 2 state space).

## Files

- `model.jl` — params, layout (3 axes), the four-stage chain, prices.
- `steady_state.jl` — outer damped Picard on `(K_home, K_abroad, L_home, L_abroad)`.
- `../notebooks/spatial.jl` — Pluto-style four-section walkthrough.
