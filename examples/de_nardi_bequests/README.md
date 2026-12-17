# De Nardi (2004) — bequests, inheritance & wealth concentration

Finite-lived agents save over the life cycle and leave **bequests** (voluntary
warm-glow + accidental) when they die. Inherited wealth links one generation to
the next into a **dynasty**, fattening the top tail of the stationary wealth
distribution relative to a model without bequests.

## The household block (dogfooding)

The solved block is one age-slice `∘`-chain of **exported stages only**:

```julia
MarkovStage(:income)               # persistent earnings risk
∘ WealthChangeStage(receipt)       # cash-on-hand (1+r)b + y(age)·ε
∘ ConsumptionSavingsStage(:wealth) # pick next assets a', c = x − a'
∘ ExogenousExit(survival, bequest) # mortality + value of dying
```

- **Exit at every age.** `ExogenousExit` applies at *every* age with an
  env-dependent survival closure `s(env.age)` (accidental bequests arise at every
  age, not only the terminal one); the age enters only through the per-age
  `env`.
- **Warm-glow bequest.** The exit composite's required `bequest` field is
  `b(a') = φ·u_crra(a' + κ)` — the joy-of-giving value of the assets `a'` carried
  into death. `κ` makes bequests a luxury good (only the rich leave them),
  De Nardi's mechanism for the fat tail. This raises the continuation value
  with `a'`, so the bequest motive shows up as extra saving.
- **The N-fold product.** `de_nardi_household` builds `replicate_across` of the
  chain over `:age`; `test/test_example_de_nardi_bequests.jl` uses it to exercise
  the product-over-regridding-chains construction. The driver solves the age
  chain.
- **No new stages.** No `@definestage`, no custom kernel/forward!/backward!, no
  `src/` edits. Everything below is example-side driver code.

## The dynastic closure (example-side)

`steady_state.jl` runs the dynastic fixed point, one outer loop over the age-slice
chain:

1. **The cohort pass** — `solve_transition_given_env_path!` on the one-period
   chain along the per-age env path: the backward sweep `a = N…1` (terminal value
   zero; the warm-glow bequest is inside the exit stage) seats every age's
   policy, then the forward sweep pushes the newborn cohort `a = 1…N`. The exit
   composite leaks the dying fraction each age, and its `bequest_w` `at_start`
   moment reports the assets those deaths bequeath, with the whole final cohort
   counted as dying (there is no age N+1).
2. **Dynastic fixed point.** The dynasty links the assets the dying bequeath to
   the assets newborns inherit. We iterate the newborn inherited-wealth
   distribution `g`: seed a unit cohort with `g` through an **`EntryStage(entry =
   g)`** (the dynastic link is exactly `EntryStage`'s `g`), run the cohort pass,
   tally the cross-age bequest distribution from the moments, and set the next
   `g` to it.

The bequest masses telescope to 1 — every cohort dies out by age `N+1` — so
**one death funds one newborn**: a genuine cross-generation stationary
distribution. This is the **full** dynastic closure (not a single-generation
simplification).

## Run

```
julia --project=. examples/de_nardi_bequests/steady_state.jl
```

Representative output (default calibration, `N = 20`, `N_w = 100`):

```
dynastic closure        : 8 iters, final |Δg| = 6.8e-08
V finite                : true
newborn mass / total pop: 1.0000 / 14.8567
surviving mass age 1→N  : 1.0000 → 0.3744
mean wealth (pooled)    : 0.7601
asset profile 1/peak/N  : 0.602 / 1.868 (age 15) / 0.304
top 10% wealth share    : 0.3431
top 1%  wealth share    : 0.0478
```

## Moments

- **mean wealth** (pooled cross-section over living ages),
- **top-decile / top-percentile wealth share** (the concentration the bequest
  channel fattens),
- **total mass** (pooled over the shrinking cohort) and the surviving-mass
  profile.
