# Roy (1951), "Some Thoughts on the Distribution of Earnings"

## Mechanism

Each worker has a fishing skill and a hunting skill, jointly log-normal, and takes the occupation
that pays its skills best: earnings `π_k·s_k` in occupation k at the price `π_k` of a unit of that
skill. There are no switching costs, no saving and no future; every period a fresh cohort draws its
skills and chooses. Because workers sort by comparative advantage, the workers in an occupation are
not a random sample of the population, and each occupation's earnings reflect who selects into it.
With the fishing skill more dispersed than the hunting skill and the two correlated strongly
enough (`ρ > σ_hunt/σ_fish`), fishers are better than average at fishing and hunters worse than
average at hunting. Skill prices are the caller's; the driver varies the fishing price.

## Chain

```julia
draw_fish ∘ draw_hunt ∘ choose ∘ earn ∘ no_future
```

over `(s_fish, s_hunt, occupation)`, 61 grid points per log skill over ±3 s.d.

| Stage | Role |
|---|---|
| `MarkovStage` (`:s_fish`) | A fresh draw of the fishing skill from its marginal. |
| `MarkovStage` (`:s_hunt`) | A draw of the hunting skill conditional on the fishing skill. |
| `ArgmaxStage` (`:occupation`) | The occupation with the higher earnings; no cost of moving. |
| `UtilityStage` | Earnings `π_k·s_k`, prices read from `env`. Carries the share and selection moments. |
| `TimeDiscountingStage` | β = 0: the choice is one-period. |

## Results

σ_fish = 0.6, σ_hunt = 0.3, ρ = 0.8:

```
π_fish   ΣΛ         share fishing   E[log s_f | F] − E[log s_f]   E[log s_h | H] − E[log s_h]   E[log y | F]   E[log y | H]
 0.80   1.000000          0.2877                        0.6308                       -0.0629         0.4076        -0.0629
 0.90   1.000000          0.3969                        0.5172                       -0.0841         0.4118        -0.0841
 1.00   1.000000          0.5149                        0.4123                       -0.1081         0.4123        -0.1081
 1.10   1.000000          0.6031                        0.3404                       -0.1278         0.4357        -0.1278
 1.20   1.000000          0.6863                        0.2750                       -0.1486         0.4573        -0.1486
```

The share in fishing rises with its price. Fishing is positively selected and hunting negatively
at every price, as Roy's model predicts when `ρ > σ_hunt/σ_fish`. At equal prices the closed form
for the bivariate normal gives a fishing share of 0.5 and selection of +0.428 and −0.107; the grid
gives 0.515, +0.412 and −0.108. Raising the fishing price draws in workers with weaker fishing
skills, so the fishers' advantage over the population shrinks while the hunters left behind are
more negatively selected.

## Run

```bash
julia --project=. examples/roy/steady_state.jl
```
