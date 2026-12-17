# Cocco–Gomes–Maenhout (2005) — life-cycle portfolio choice

A finite-horizon household that **saves and chooses a risky portfolio share**
in the presence of non-tradable, hump-shaped labor income. Labor income is a
bond-like implicit asset (human wealth): when young, human wealth dwarfs
financial wealth, so the household tilts its *financial* portfolio heavily
toward equities; as financial wealth accumulates and human wealth runs down
with age, the risky share descends toward the Merton interior level. The
age-declining risky share is the CGM signature.

## The household block (existing stages only)

The block is one within-period chain of existing stages over the
`(wealth, income)` layout:

```
IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘ Portfolio
```

| stage | library object | role |
|---|---|---|
| `IncomeShock` | `MarkovStage(:income)` | persistent earnings risk |
| `Receipt` | `WealthChangeStage` | cash-on-hand `x = b + y(age)·ε` (no `(1+r)` — see below) |
| `ConsumptionSavings` | `ConsumptionSavingsStage` | picks invested wealth `b'`, `c = x − b'` |
| `Portfolio` | `GaussianLoadingStage` (portfolio reading: anchor = `R_f`, increment = excess return) | picks the continuous risky share `θ ∈ [0, 1]`; next wealth `b'·(R_f + θ·(μ_x + σ_x·Z))`, the Gaussian excess moment-matched to the equity calibration |

**No bespoke stage.** This is the four-stage portfolio chain. The one subtlety
versus the plain `life_cycle` example: `Receipt` carries **no** `(1+r)` factor,
because the gross return is delivered entirely by the portfolio stage (the
risk-free leg `R_f` plays the role of `1+r`). Baking a return into `Receipt`
too would double-count it.

The finite-horizon solve is `solve_transition_given_env_path!` run along the
age-indexed env path in `steady_state.jl`: the age-earnings hump `y(age)` rides
in `env`, one backward sweep sets the value from the zero terminal
continuation, and one forward sweep carries the newborn cohort age by age.

## Reading the risky share per age

The chain carries **two** choosing leaves (savings and the risky share). The
risky share is read as the `mean_risky_share` moment attached at the start of
the portfolio leaf: θ*[cell] is indexed by *post-savings* wealth `b'`, so the
moment weights it by the distribution entering the portfolio — the one produced
by the leading sub-stages (shock → receipt → savings) — not the start-of-period
distribution. The solver evaluates the moment against the cohort entering each
age, so it reads as one value per age.

## Results (`σ = 4`, premium ≈ 5%, N = 25)

```
age :  θ*(age)   mean financial wealth
  1 :  1.000     1.49
  4 :  0.998     0.84
  8 :  0.935     0.63     ← initial buffer bottoms out
 14 :  0.996     1.30
 19 :  0.671     2.23
 21 :  0.532     2.48     ← peak financial wealth
 24 :  0.529     1.07
```

- **High when young, declining with age.** θ* is at the cap (full equity) for
  the young, then descends monotonically over the back half of working life
  toward the **Merton interior share ≈ 0.28** as human wealth depletes. This
  is the CGM signature.
- Mean cross-sectional wealth ≈ 1.29; the financial-wealth profile is
  hump-shaped, peaking (~2.5) at age 21, just after retirement.
- The terminal age reads θ* = 0 mechanically (no bequest ⇒ `b' = 0`).

## Limitation surfaced by the dogfood

The package's `GaussianLoadingStage` allocates over **financial** wealth; it does
not augment human capital as an explicit riskless asset the way CGM's closed
form does. Consequently a household at (or near) zero financial wealth sits in
the extremely concave region of the CRRA value function and **de-risks** —
the opposite of the CGM young, who hold ~100% equity precisely because their
large bond-like human wealth substitutes for the riskless asset. To recover
the high-young share without a bespoke human-wealth-augmented portfolio stage
(forbidden here), newborns are seated with a financial endowment (≈ 1.5× peak
earnings, `w0_init`), which keeps them above the concavity floor through the
early ages. Fully reproducing CGM's flat-high young share with literally zero
initial wealth would require that bespoke stage.

## Run

```
julia --startup-file=no --project=. examples/cocco_gomes_maenhout/steady_state.jl
```
