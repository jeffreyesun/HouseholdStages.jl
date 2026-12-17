# Klette and Kortum (2004) — firms as collections of product lines

## Mechanism

A firm is its number of product lines `n`, each earning a profit of one a period. Each period the
firm chooses the probability `θ` of adding a line through research, at a cost `(c/n)·θ²/2` that is
homogeneous in research and size, so the innovation probability it chooses is proportional to its
size. Each line is then lost to a competitor's innovation with probability `μ`, independently, and a
firm that loses its last line exits. New firms enter with one line. Firm growth is independent of
size on average, and the size distribution is skewed: most firms hold one or two lines. The
destruction rate is exogenous; in the paper it is the aggregate innovation rate, pinned by free entry,
and that general equilibrium is the caller's. Entry is set so the mass of firms is one.

## Chain

```julia
firm = profit ∘ research ∘ discount ∘ destroy ∘ entry
```

| Stage | Exported stage | Role |
|---|---|---|
| profit | `UtilityStage` | Profit `π·n`. |
| research | `MixingStage` (`:lines`) | Probability `θ` of moving up one line (`K_A`) against staying (`K_B`), at cost `(c/n)·θ²/2`. |
| discount | `TimeDiscountingStage` | Discounts by `β = 0.95`. |
| destroy | `MarkovStage` (`:lines`) | Binomial loss of lines at rate `μ = 0.08`; a firm left with none drops out of the population. |
| entry | `EntryStage` | Entrants with one line, mass `env.entry`. |

The outer loop solves once at unit entry and once at the entry that holds the firm mass at one:
values do not depend on entry and the stationary mass is proportional to it.

## Results

Sizes `1…25`; `π = 1`, `c = 150`.

```
ΣΛ                           = 1.000000
entry = exit rate            = 0.0474
mean lines per firm          = 1.7701
size shares n = 1…6          = [0.6097, 0.2058, 0.0912, 0.0447, 0.0230, 0.0121]
logarithmic law, n = 1…6     = [0.5631, 0.2036, 0.0982, 0.0532, 0.0308, 0.0186]
share above n = 20            = 8.58e-08
innovation per line, n = 1…6 = [0.0579, 0.0579, 0.0579, 0.0579, 0.0579, 0.0579]
lines created / destroyed    = 0.14980 / 0.14980
```

The innovation probability per line is the same at every size, so expected growth is independent of
size, as in the paper. The size distribution is skewed, close to the logarithmic law
`x^n/(−n·log(1 − x))`, `x` the per-line innovation rate over `μ`, that the paper derives in
continuous time. Lines created by incumbents and entrants equal lines destroyed, so `μ` is the
economy's innovation rate per line.

## Run

```bash
julia --project=. examples/klette_kortum/steady_state.jl
```
