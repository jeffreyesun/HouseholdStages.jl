# Guvenen–Kuruşçu (2010) — human capital with permanent ability types

A Ben-Porath human-capital life cycle in which households differ in a **permanent
ability type**. Higher-ability types face a lower effort cost of producing human
capital, invest more, and reach higher human capital — widening the lifetime-earnings
distribution. That cross-type widening is the paper's headline.

## Household block — existing stages only

```
block(type k) = ArgmaxStage(:h) ∘ TimeDiscountingStage
Population    = product(block(1), …, block(n); axis = :type)
```

The household block **per ability type** is exactly `examples/human_capital`'s
single investment block on the `:h` axis — an `ArgmaxStage` discounted by a
`TimeDiscountingStage`: from human capital `h` the agent chooses
`h'`, with pairwise reward `R·h − effort_cost(h' − (1−δ)h; env)` where
`effort_cost(i; env) = R·(i/a)^{1/γ}` is a convex cost on gross
investment `i = h' − (1−δ)h` and `R·h` is the flow. The skill price `R` and the
type-specific ability path `a(t)` arrive through `env`.

## Where the `⊕`-over-types lives: `product` along a `:type` axis

The population is the **direct sum** of the per-type blocks, built with the
package's `product` along a `:type` axis. Each block declares `:type` a size-1
singleton; `product` grows it to one slice per type, and the block's stages run
each type's slice independently (no transition across types — a household keeps
its type forever). The per-type ability path rides `env.a`, a vector indexed by
the type's position; each block's reward closure captures its own type index, so
one shared `env` hands every type its own ability.

## The life-cycle solve

`solve_transition_given_env_path!` runs the block along an age-indexed `env`
path: the backward sweep is the finite-horizon Ben-Porath induction from
`V_{N_age+1} = 0`, and the forward sweep pushes a unit point mass at `h0` through
every age. The block's `mean_h` and `mean_earnings` moments keep `:type`, so the
driver reads the per-type age profiles off one solve and aggregates them by
population share.

## Driver (example-side, allowed)

`steady_state.jl`:
- `gk_life_cycles()` — one transition-path solve of the block, sliced into the
  per-type life-cycle profiles and cohort panels.
- `gk_economy()` — aggregates the per-type cross-sections by population share and
  reports the cross-type comparison.

Three ability types (`low`/`mid`/`high`, shares `0.30/0.40/0.30`) differ in their
`(a_young, a_old)` ability profiles.

## Run

```
julia --startup-file=no --project=. examples/guvenen_kuruscu/steady_state.jl
```

Confirmed output: `V` finite for all types, cohort mass conserved (`1.0`) for every
type at every age. Per-type results:

| type | share | a_y→a_o   | peak h | lifetime h̄ | lifetime earn |
|------|-------|-----------|--------|-------------|---------------|
| low  | 0.30  | 0.22→0.03 |  6.53  |   4.23      |   169.3       |
| mid  | 0.40  | 0.32→0.04 | 13.38  |   8.50      |   340.0       |
| high | 0.30  | 0.46→0.06 | 40.36  |  25.97      |  1038.7       |

Higher-ability types invest more and reach higher human capital, giving a
**high/low lifetime-earnings ratio of 6.13** — far wider than within-type
dispersion. Population-weighted lifetime earnings `498.4`. This is the
Guvenen–Kuruşçu headline: permanent ability heterogeneity, amplified through
Ben-Porath investment, is a primary driver of lifetime-earnings inequality.
