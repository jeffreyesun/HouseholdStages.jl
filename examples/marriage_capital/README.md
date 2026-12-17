# Marriage-specific capital (Becker 1973) — within-match life cycle

A couple invests in match-specific capital `m` that raises the surplus of staying
together. The capital decays, and the per-period **separation hazard falls** with
match capital: better-invested matches are more stable.

## Household block — existing stages only

```
Household block = MatchInvestStage ∘ SeparationStage
                = (ArgmaxStage(:match_capital) ∘ TimeDiscountingStage)  ∘  MarkovStage(:married | match_capital)
```

State = `(match_capital, married)`, with `:married` the 2-state axis `[1, 0]`
(married, separated/absorbing). `∘` runs the LEFT stage first: invest in the match,
then draw the separation shock on the chosen match capital.

- **`MatchInvestStage`** — an `ArgmaxStage` on `:match_capital` discounted by a
  `TimeDiscountingStage`: from match capital `m` the couple chooses
  next stock `m'`, with pairwise reward `1{married}·R·m − effort_cost(m' − (1−δ)m; env)` where
  `effort_cost(i; env) = R·(i/a)^{1/γ}` is a convex cost on gross investment
  `i = m' − (1−δ)m`
  (`δ` = match depreciation) and `R·m` is the match flow
  (Becker's match-specific surplus), paid only while married. The same construction as `examples/human_capital`
  and `examples/health`, different flow.
- **`MarkovStage(:married | match_capital)`** — a 2×2 column-stochastic transition
  with the separated state absorbing, supplied as a match-capital-dependent dep
  closure `(; match_capital) -> [stay(m) 0; 1−stay(m) 1]` (rows = after, columns =
  before). The retention
  probability `stay(m)` is a **logistic increasing in `m`**, so the separation
  hazard `1−stay(m)` falls with match capital. Economic data fed to the existing
  stage — not a new stage.

This is **structurally identical to `examples/health`** (Grossman): a Ben-Porath
investment in a stock composed with a stock-dependent survival Markov. The relabel
is `:health→:match_capital`, `:alive→:married`, mortality→separation hazard.

## Driver (example-side, allowed)

`steady_state.jl` is a finite-horizon **within-match cohort** solve with the
exported `solve_transition_given_env_path!`: the solver seats each duration's
investment policy on the duration-indexed env path (terminal continuation `V =
0` past the last duration) and pushes a couple "born" married at `m0` forward
through the durations. Each period a `1−stay(m)` share of the married mass moves
into the absorbing separated state, so the married sub-mass traces the separation
curve. The duration-specific investment efficiency `a` rides in `env`, and the
block's `at_start` moments are paired with the cohort entering each duration.

### Why finite-horizon, not stationary

A stationary distribution with separation but no match **formation** leaks all mass
into the absorbing separated state. A nondegenerate stationary married-mass would
need a forward mass-injection source (new couples entering), i.e. the two-sided
matching / formation problem. The within-match cohort sidesteps that honestly.

## Scope: within-match only (formation is two-sided matching)

This example builds **only the within-match investment + capital-dependent
separation hazard**. The two-sided match **formation / bargaining** (who marries
whom, how surplus is split, the inflow of new couples) is **out of scope** — a
matching gap, not a household-stage composition. What is built here is the Becker
within-match margin in full.

## Run

```
julia --startup-file=no --project=. examples/marriage_capital/steady_state.jl
```

Confirmed output: total grid mass conserved at `1.000000` every duration (mass
accumulates in the absorbing separated state), `V` finite everywhere, married rate
decaying `1.00 → 0.78 (mid) → 0.12 (end)` along the separation curve, separation
hazard `0.76` at low `m` vs `0.01` at high `m` (falls with capital), mean match
capital among the still-married hump-shaped (peak `19.08` at duration 10), expected
relationship length `24.4` periods.
