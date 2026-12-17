# Kennan and Walker (2011), "The Effect of Expected Income on Individual Migration Decisions"

## Mechanism

A young worker lives in one of J states. Each year it chooses where to live next year, a logit
choice under Gumbel payoff shocks. Its flow payoff is α₀ times income at the current location, a
climate amenity (cooling degree-days) and a premium α_H for living in its home state. A move pays a
cost Δ that rises with distance and age and falls for an adjacent state, for a populous destination
and for a return to the previous location. A second type, half the population, never moves.

Income is the state's mean wage μⱼ plus a permanent location match υ, which takes one of three
equally likely values. The worker sees υ only by living in a location, so migration is search. A
worker with a bad draw moves on to draw again or goes back where it came from. Individual fixed
effects, transient shocks and the age profile of wages add the same amount to every choice, so,
as the paper says, they do not affect migration and are left out.

The worker remembers the matches at its current and previous locations, the paper's limited
history M = 2. A move anywhere else draws a fresh match, the paper's transition in §4.5.

## Chain

```julia
earn ∘ migrate ∘ draw_A ∘ draw_B ∘ fill_A ∘ fill_B ∘ move ∘ forget ∘ discount ∘ age ∘ enter
```

The chain runs over `(type, home, locA, locB, at, υA, υB, age, dest)`, one pass a year. Memory is
two slots, A and B, each a location and its match, and `:at` names the occupied slot. Staying changes
nothing. Returning flips `:at`. A move to a new location overwrites the other slot and flips `:at`.
No two axes are ever swapped, so each update is a `MarkovStage` on one axis. A worker who has never
moved has both slots at home.

| Stage | Role |
|---|---|
| `UtilityStage` | α₀(μ + υ) at the current location, the climate amenity and the home premium. |
| `MigrationStage(:dest)` | Logit choice of next year's location on its own axis, paying Δ; Δ is infinite for the stayer type. |
| `MarkovStage(:υA)`, `(:υB)` | A move to a new location draws its match from the prior, in the slot about to be overwritten. |
| `MarkovStage(:locA)`, `(:locB)` | That slot takes the destination. |
| `MarkovStage(:at)` | A mover now lives in the other slot. |
| `ForgetfulSumStage(:dest)` | The destination has been absorbed into the slots. |
| `TimeDiscountingStage` | β = 0.95 a year. |
| `AdvanceAgeStage` | The oldest leave after their last choice at 59, so v = 0 at T + 1 with T = 40. |
| `EntryStage` | A cohort at age 20 in its home state, split by type and with its first match drawn. |

The block composes exported stages only.

### Learning on arrival, with one kernel

The worker in this model does not learn by Bayes. Footnote 11 of the paper assumes it sees η and υ,
and leaves Bayesian learning as an extension. What it learns is a location's match, revealed in full
when it arrives. The draw on arrival is a prior draw: the worker's belief about a location it has
never lived in is the prior, and that is also nature's distribution for the population arriving
there, since no unseen match has steered any choice. So one kernel serves both V and Λ. The draw
moves mass on purpose, the way nature's draw of ability does in the Arcidiacono example. The block
has no posterior redraw and carries no hidden state, so the belief-gap check that example needs has
nothing to check here.

Forgetting is part of the paper's model too. A worker returning to a location it left two or more
moves ago draws a fresh match, as in the paper's reduced state space, which the econometrician
shares.

## Results

```
Kennan and Walker (2011): migration for expected income, with location matches learned on arrival
  VFI iters = 41, Λ iters = 41
  ΣΛ (forty cohorts of 1/40)             : 1.000000000000

  Annual migration rate (the paper's Table VIII)
                 all      not at home   at home
    20–25        0.24%      22.12%       0.17%
    26–34        0.18%      17.27%       0.09%
    20–34        0.20%      18.69%       0.12%
    35–59        0.07%       6.48%       0.04%

  Moves by kind, % of all moves (the paper's Table I, high-school column)
    home 41.4%   back to the previous location 6.6%   onward 52.0%

  Out-migration of the mover type by the match where it lives
    υ = −0.384: 0.35%   υ = 0: 0.23%   υ = +0.384: 0.17%

  Population by state, % of the age group
                   WV     OK     MO     RI     MD
    age 20    11.30% 19.89% 32.32%  6.31% 30.18%
    age 25    11.23% 19.91% 32.26%  6.34% 30.25%
    age 34    11.17% 19.90% 32.27%  6.34% 30.32%
    age 59    11.14% 19.89% 32.26%  6.36% 30.35%

  Labour-supply elasticity of MO to a 10% wage rise, after 5 / 10 / 15 years (paper: about 0.5)
    0.032 / 0.041 / 0.043
```

The population's mass is one. The driver asserts it, asserts that the stayer type never moves, and
asserts that out-migration falls as the match improves.

The paper's patterns show up. Migration falls with age. A worker away from home is far more
likely to move than one at home (18.7% against 0.12% a year at 20–34; the paper has 13.4% against
1.7%), because the home premium and the cheap return pull it back. Return moves are a large share
of all moves: 41% go home and 7% back to the previous location, against 33% and 7% in the paper's
Table I. Out-migration falls as the match improves, from 0.35% at a bad match to 0.17% at a good
one, the paper's headline that workers leave bad draws. People drift slowly from the low-wage
states, WV and OK, towards MD, the high-wage one.

The levels are an order of magnitude below the paper's because there are four destinations here,
not 49. Under the logit, the probability of moving scales roughly with the number of destinations,
and 0.17% × 49/4 ≈ 2.1%, the paper's at-home rate at 20–25. The labour-supply elasticity is small
for the same reason: few origins feed a state's inflow. Its rise over the first ten years and its
leveling off after that follow the timing of the paper's Figure 1.

Relative to the paper:

- Five states, the ones Table III reports at the quantiles of its state means (WV, OK, MO, RI, MD),
  in place of fifty. Their centroids, 1990 populations and cooling degree-days are approximate.
  Adjacency is WV–MD and OK–MO. Cohorts start at home with weights given by population.
- The base model of Table II, column 1: no location match in preferences, which the paper finds
  negligible and drops for the same reason.
- Wages are in the paper's unit, fixed by Table III's match of ±$8,366 against Table II's 0.384.
  The wage rise in the counterfactual is 10% of Table III's $42,850 for a 30-year-old.
- Population enters Δ in tens of millions. The paper labels it in millions, but Table IV's average
  mover's destination population of 0.728 makes sense only in tens of millions.
- Age enters Δ in years, at 20 to 59, as Table IV's costs imply.

## Run

```bash
julia --project=. examples/kennan_walker/steady_state.jl
```

## References

- Kennan and Walker (2011), "The Effect of Expected Income on Individual Migration Decisions,"
  *Econometrica* 79(1), 211–251.
- Rust (1994), "Structural Estimation of Markov Decision Processes," in *Handbook of Econometrics* 4.
