# Rogerson (1988): Indivisible labor, lotteries and equilibrium

## Mechanism

Each member of a large family either works a fixed shift n̄ or does not work. The family trades
employment lotteries under complete markets: it chooses the probability θ that a member works, and
insurance gives every member the same consumption whatever the outcome. Its problem becomes

```
max  log c − B·θ   s.t.  c + a′ = (1 + r)·a + w·n̄·θ + T,
```

utility linear in employment, with B the disutility of a shift. The lottery convexifies the
indivisibility, so employment takes any value in [0, 1], and since hours carry no curvature of their
own, the intertemporal (Frisch) elasticity of aggregate labor supply is infinite: a wage rise that
lasts one period, its earnings saved, moves employment by far more than a permanent one. With log
utility the first-order condition w·n̄/c = B pins consumption at w·n̄/B: any change in nonlabor
income T is absorbed by employment alone.

## Chain

```
choose ∘ budget ∘ savings
```

| Stage | Library stage | Role |
|---|---|---|
| choose | `ArgmaxStage` on the employment axis | Chooses the employment rate θ from 41 levels in [0, 1]; the reward is −B·θ, the same from every origin. |
| budget | `WealthChangeStage` on wealth | Cash on hand (1 + r)·a + w·n̄·θ + T, the insured labor income paid to every member. |
| savings | `ConsumptionSavingsStage` on wealth | Chooses next period's wealth; utility log c; carries the consumption moment. |

Prices are exogenous, so each steady state is one call to the inner solver, and the temporary wage
rise is one call to `solve_transition_given_env_path!` from the steady state.

## Results

β = 0.96, r = 0.02, n̄ = 1, B = 2, 40 wealth nodes:

```
   w     T     employment  consumption  w·n̄/B    mean wealth  ΣΛ
  1.0   0.0     0.5117      0.5119      0.5000    0.0127       1.000000
  1.0   0.2     0.3117      0.5119      0.5000    0.0127       1.000000
  1.2   0.0     0.4909      0.5893      0.6000    0.0086       1.000000
  1.2   0.2     0.3224      0.5869      0.6000    0.0050       1.000000
  at w = 1.0: ∂employment/∂T = -1.000 (−1/(w·n̄) = -1.000), ∂consumption/∂T = -0.000
  at w = 1.2: ∂employment/∂T = -0.843 (−1/(w·n̄) = -0.833), ∂consumption/∂T = -0.012
```

The wage then rises by a share x for period 1 only, from the steady state at w = 1, T = 0:

```
Wage 1.0·(1 + x) in period 1 only, from the steady state (employment 0.5117); saving pays only above x = 1/(β(1+r)) − 1 = 0.0212
   x      employment t=1   t=2      t=3      Δlog θ_1 / Δlog w   ΣΛ_T
  0.01     0.5117         0.5062   0.5118       0.00              1.000000
  0.03     0.8639         0.1144   0.5247      17.72              1.000000
  0.05     1.0000         0.0072   0.4735      13.73              1.000000
  0.20     1.0000         0.0000   0.3258       3.68              1.000000
```

Employment is interior, at about one half, although each member's labor is all or nothing.
Consumption sits within 2% of w·n̄/B, the gap set by the grid of employment rates, and does not
move when nonlabor income rises by 0.2: employment falls one for one instead, as linear utility in
employment implies. A 20% higher wage raises consumption from 0.5119 to 0.5893 and leaves
employment almost unchanged (0.5117 to 0.4909), the income and substitution effects of log utility cancelling.

The same 20% rise lasting one period sends employment to its corner of 1.0000, and the next period
it falls to zero while the family consumes what it saved. A 3% rise lifts employment from 0.5117 to
0.8639, an implied elasticity of 17.72; at 5% and 20% the response is capped by the corner, so the
printed elasticities of 13.73 and 3.68 are lower bounds. A 1% rise leaves employment unchanged:
the family is impatient (r below 1/β − 1) and holds almost no wealth, so it works more today only if
the extra earnings, saved, are worth more than their cost in leisure, which needs x above
1/(β(1+r)) − 1 = 0.0212. Above that threshold the intertemporal response is bounded only by the
corners θ = 0 and θ = 1, the infinite Frisch elasticity of the paper.

Simplified relative to the paper: the lottery under complete markets enters through its
equivalent, a choice of the employment rate on a grid with every member paid the insured income,
rather than a `MixingStage` between the working and non-working transitions, whose mass would leave
the two outcomes with different wealth and so without the insurance that makes the lottery
Rogerson's. The family is a single representative household facing exogenous prices.

## Run

```
julia --project=. examples/rogerson/steady_state.jl
```
