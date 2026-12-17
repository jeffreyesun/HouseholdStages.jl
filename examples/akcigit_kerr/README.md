# Akcigit and Kerr (2018) — internal and external research

## Mechanism

A firm holds `n` product lines at a common quality `q`, earning `q` a period on each. It has two
research margins. Internal research improves its own products: with probability `θ_I`, chosen at
cost `c_I·θ_I²/2`, its quality rises a step of 0.1, raising the profit on all `n` lines. External
research takes over another firm's product: with probability `θ_E`, chosen at cost `c_E·θ_E²/2`, the
firm adds a line. The gain from internal research grows with the number of lines it is spread over;
the gain from one more line does not, so large firms lean toward improving their own products.
Quality falls a step with probability `δ_q`, each line is lost to creative destruction with
probability `μ`, a firm with no lines exits, and entrants arrive with one line at the median quality.
The destruction rate is exogenous, its general equilibrium the caller's; entry is set so the mass of
firms is one.

## Chain

```julia
firm = profit ∘ internal ∘ external ∘ discount ∘ obsolete ∘ destroy ∘ entry
```

| Stage | Exported stage | Role |
|---|---|---|
| profit | `UtilityStage` | Profit `π·n·q`. |
| internal | `MixingStage` (`:quality`) | Probability `θ_I` of a quality step up (`K_A`) against staying (`K_B`), at cost `c_I·θ_I²/2`. |
| external | `MixingStage` (`:lines`) | Probability `θ_E` of one more line (`K_A`) against staying (`K_B`), at cost `c_E·θ_E²/2`. |
| discount | `TimeDiscountingStage` | Discounts by `β = 0.95`. |
| obsolete | `MarkovStage` (`:quality`) | Quality falls a step with probability `δ_q = 0.2`. |
| destroy | `MarkovStage` (`:lines`) | Binomial loss of lines at rate `μ = 0.08`; a firm left with none drops out of the population. |
| entry | `EntryStage` | Entrants with one line at the median quality, mass `env.entry`. |

Each research stage carries, by size, the mass entering it, its chosen probability and its spending.
The outer loop solves once at unit entry and once at the entry that holds the firm mass at one.

## Results

Sizes `1…20`, 15 quality levels on `[1, 2.4]`; `c_I = 30`, `c_E = 60`.

```
ΣΛ                              = 1.000000
entry = exit rate               = 0.0217
mean lines / mean quality       = 2.3012 / 1.4420
size shares n = 1…6             = [0.2980, 0.3326, 0.2152, 0.1005, 0.0376, 0.0119]
internal probability, n = 1…6   = [0.0543, 0.0771, 0.1027, 0.1310, 0.1602, 0.1878]
external probability, n = 1…6   = [0.1861, 0.1693, 0.1702, 0.1774, 0.1879, 0.1999]
internal share of R&D, n = 1…6  = [0.0498, 0.1102, 0.1715, 0.2288, 0.2774, 0.3157]
```

The internal research probability rises more than threefold from one line to six while the external
one stays near 0.18, so the internal share of research spending rises from 5% to 32% with size: large
firms lean toward improving their own products, as Akcigit and Kerr find.

## Run

```bash
julia --project=. examples/akcigit_kerr/steady_state.jl
```
