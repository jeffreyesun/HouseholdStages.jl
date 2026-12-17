# Midrigan and Xu (2014) — entry into a modern sector under a collateral constraint

## Mechanism

A producer carries net worth `a`, productivity `z` and a sector. In the traditional sector it earns
a capital-free income `w`. In the modern sector it rents capital up to a collateral limit
`k ≤ λ·a` and earns `π(a, z) = z·k^α − (r+δ)·k` at `k = min(k*, λa)`, the producer of
`collateral_investment`. After producing, a traditional producer chooses whether to enter the
modern sector, paying a fixed cost `F` out of cash-on-hand, and a modern producer chooses whether
to leave, for free; the new sector takes effect next period. It then saves next net worth out of
what remains. A poor but productive producer is kept out of the modern sector twice: it cannot
pay `F`, and once inside it would run capital capped by `λa`, so its marginal product of capital
stays above the user cost `r+δ`. Prices `r` and `w` are exogenous.

## Chain

```julia
produce = WealthChangeStage(layout; axis = :wealth,
    wealth_post = (; wealth, z, sector, env) -> (1 + env.r) * wealth + sector_income(wealth, z, sector, env))
choose = ArgmaxStage(layout, full; axis = :switch,
    reward = (; before, after, wealth, sector, env) ->
        after == 2 && sector == TRADITIONAL && wealth - env.F < p.a_min ? -Inf : 0.0)
payentry = with_moments(WealthChangeStage(full; axis = :wealth,
        wealth_post = (; wealth, sector, switch, env) ->
            switch == 2 && sector == TRADITIONAL ? wealth - env.F : wealth);
    switch_mass = at_start((; switch) -> switch == 2 ? 1.0 : 0.0; by = (:wealth, :z, :sector)),
    cell_mass   = at_start(1.0; by = (:wealth, :z, :sector)))
setsector = WealthChangeStage(full; axis = :sector,
    wealth_post = (; sector, switch) -> switch == 2 ? TRADITIONAL + MODERN - sector : sector)
forget  = ForgetfulSumStage(full; axis = :switch)
savings = ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)), axis = :wealth)
shock   = MarkovStage(layout; axis = :z, transition_matrix = P_z')

hh = produce ∘ choose ∘ payentry ∘ setsector ∘ forget ∘ savings ∘ shock
```

The layouts are `(:wealth, :z, :sector, :switch)`: `:sector` takes the values 1 (traditional) and 2
(modern), and the choice axis `:switch` is a singleton in `layout` and {1 = stay, 2 = switch} in
`full`.

| Stage | Role |
|---|---|
| `WealthChangeStage(:wealth)` (produce) | Net worth to cash-on-hand `(1+r)a + w` in the traditional sector, `(1+r)a + π(a, z)` in the modern one; the collateral cap `min(k*, λa)` sits in the closed-form profit. |
| `ArgmaxStage(:switch)` (choose) | Stay or switch sector, comparing the two continuations; entry is unavailable when cash-on-hand cannot cover `F`. |
| `WealthChangeStage(:wealth)` (pay entry) | A traditional producer that switches pays `F`. Carries two moments on the distribution entering it, kept over (cash-on-hand, z, sector): the mass that switches and the total mass. |
| `WealthChangeStage(:sector)` (set sector) | A switcher moves to the other sector for next period. |
| `ForgetfulSumStage(:switch)` | Collapses the choice axis. |
| `ConsumptionSavingsStage(:wealth)` | Chooses next net worth `a'`; CRRA over `c = cash − a'`. |
| `MarkovStage(:z)` | Draws next period's productivity, AR(1) in logs, Rouwenhorst with 7 states. |

The shock comes last, so the stationary distribution at the end of the chain is the distribution of
`(a, z, sector)` at the production point, and the moments read straight off it. The ratio of the
two moments on pay entry is the share that switches in each cell; the entry and exit rates sum
them by sector, and the entry threshold at each `z` is the least net worth, over populated
traditional cells only (mass above `1e-12`), where most of the cell's mass enters.

## Results

Calibration: `α = 0.33`, `δ = 0.06`, `r = 0.04`, `w = 0.8`, `λ = 1.5`, `F = 2`, `β = 0.93`,
`σ = 1.5`, `ρ_z = 0.9`, `σ_z = 0.3`; 300 log-spaced net-worth points on `[0.05, 200]`.

```
mass ΣΛ                       = 1.00000000
mean net worth E[a]           = 7.805
modern share                  = 0.427
entry rate (of traditional)   = 0.033
exit rate (of modern)         = 0.044
modern capital per producer   = 8.787
share collateral-constrained  = 0.394   (among modern producers)
mean log MPK                  = -2.067  (frictionless: log(r+δ) = -2.303)
std  log MPK                  = 0.443   (frictionless: 0)

entry threshold a*(z), populated cells:
  z = 0.147, 0.257, 0.451, 0.792   never
  z = 1.388                        a* = 2.085
  z = 2.435                        a* = 1.529
  z = 4.272                        a* = 1.417
entry is an upper set in a at every z : true   (populated cells)
a*(z) nonincreasing in z              : true

patient producers, β = 0.955, β(1+r) = 0.9932:
mass ΣΛ                       = 1.00000000
mean net worth E[a]           = 31.334
modern share                  = 0.500
entry rate (of traditional)   = 0.045
share collateral-constrained  = 0.108
std  log MPK                  = 0.165
entry thresholds a*(z)        = never ×4, 2.085, 1.529, 1.417
```

Entry is a threshold in net worth that falls with productivity: low-productivity producers never
enter, and among the productive only those with enough net worth to pay `F` and to run a useful
capital stock do. At the baseline `β(1+r) = 0.967` producers are impatient and accumulate little,
so 39% of modern producers are collateral-constrained and log MPK has a standard deviation of 0.44
where the frictionless allocation has none.

The second solve makes producers patient, `β(1+r) = 0.993`. Net worth quadruples, the constrained share falls to 11% and the spread of log MPK to 0.16, while the
entry thresholds do not move: self-financing undoes most of the misallocation within the modern
sector, and the friction keeps working through entry, the paper's headline finding. The baseline's
large within-sector misallocation is therefore a product of its impatience.

```bash
julia --project=. examples/midrigan_xu/steady_state.jl
```

About 50 seconds, almost all of it compilation.
