# Reis (2006), "Inattentive Producers"

## Mechanism

Information is costly to acquire, absorb and process. A producer pays a planning cost K to take in
all current information. At that planning date it sets a price plan, the path of prices it will
charge, and chooses when to plan next. In between it sees nothing and follows the plan. Adjustment is
time-contingent: the producer plans at dates it chose at its last plan, whatever has happened since.

The producer's loss is the paper's second-order approximation of profits, −(p − p*)², and its desired
price p* is a random walk with drift, the log of the paper's geometric Brownian motion in marginal
cost. The plan charges E[p*_t] given what the producer saw at its last plan, a path rising with the
drift μ. The time to the next plan is the paper's optimal inattentiveness, which trades the planning
cost against the losses that accumulate as the plan drifts from p*.

The paper's planning cost K(s) depends on the state, so inattentiveness depends on the state at the
last plan. Here the cost is a persistent Markov state, at three levels, that the producer sees only
when it plans. The aggregation of many producers into the paper's model of inflation is the
caller's.

## Chain

```julia
shock ∘ drift ∘ age ∘ plan ∘ guess ∘ learn ∘ note ∘ reset ∘ pay ∘ price ∘ belief ∘ loss ∘ discount
```

The chain runs over `(gap, vintage, cost, seen, act, price)`, one pass a quarter. Under a random walk
the loss depends on p* only through its change since the last plan, so `gap` is that change,
p*_t − p*_{last plan}, and `price` is the price relative to p* at the last plan. `vintage` is the
quarters since the last plan, `cost` the planning cost now, `seen` the cost at the last plan, and
`act` the choice to plan.

| Stage | Role |
|---|---|
| `MarkovStage(:gap)` | p* moves by μ ± σ with equal odds, so the gap does. |
| `MarkovStage(:cost)` | The planning cost keeps its level, or with probability ε = 0.05 a quarter is redrawn uniformly. |
| `MarkovStage(:vintage)` | One quarter older. |
| `ArgmaxStage(:act)` | Keep the plan, or plan afresh. At the oldest vintage, J = 8, the producer must plan. |
| `MarkovStage(:cost)` | The cost is redrawn from the producer's belief given `seen` and the vintage. |
| `MarkovStage(:gap)` | A producer that plans sees p*, and its gap is 0. |
| `MarkovStage(:seen)` | A producer that plans records the cost. |
| `MarkovStage(:vintage)` | A producer that plans is at vintage 0. |
| `UtilityStage` | A producer that plans pays the cost. |
| `ArgmaxStage(:price)` | The plan's price this quarter, at no cost, on the gap's grid. |
| `MarkovStage(:gap)` | The gap is redrawn from the producer's belief given its vintage. |
| `UtilityStage` | The loss −(price − gap)². |
| `TimeDiscountingStage` | β = 0.99 a quarter. |

The block composes exported stages only.

### Choices under beliefs, mass under the truth

Between plans the producer sees neither the gap nor the cost, but the block carries both as axes: the
loss is paid at the true gap and the planning cost at the true cost, so mass moves under the truth.
The producer's choices must read only what it knows, its vintage and `seen`. So each hidden axis gets
a `MarkovStage` whose every column is the producer's belief, after the choice that must not read the
axis and before the first stage that does:

- the gap, after the price is set and before the loss: the law of the walk after j quarters from 0;
- the cost, after the choice to plan and before the cost is paid: the j-step transition of the cost
  from `seen`.

**Backward**, each redraw takes the expectation of V under the belief. The value reaching the price
depends only on the vintage, so the plan charges E[p*_t] given the last plan. The value reaching the
choice to plan depends only on the vintage and `seen`, so the producer plans at dates fixed by what it
saw at its last plan, the paper's time-contingent adjustment.

**Forward**, each redraw moves no mass at the steady state. Both choices read only the vintage and
`seen`, which are independent of the gap and of the cost's drift since the last plan. So the producers
at each (vintage, seen) already hold the gap and the cost in the belief's proportions. The joint
distributions entering and leaving each redraw are attached as moments, and the driver asserts that
they agree.

**The block is for the steady state, not for impulse responses or Jacobians.** A redraw moves no
mass only when the distribution is already consistent with the producers' beliefs. Along a transition
with a surprise to p* or to the cost, it would overwrite the truth with the belief.

### Why the cost varies

With one cost level every producer plans every d* quarters, and the stationary distribution over
vintages is not the limit of the forward iteration: the solve does not converge, the mass cycling
through the vintages with period d*. The paper's stationary distribution of inattentiveness likewise
presumes that the time between plans varies. With a persistent cost the producer's inattentiveness
depends on the cost it saw, and the distribution settles.

## Results

```
Reis (2006): inattentive producers, p* drifting μ = 0.005 a quarter with innovations ±0.01
  VFI iters = 1731, Λ iters = 819
  ΣΛ (the producers)                      : 1.000000000000
  belief redraws, max |ΔΛ| over cells     : 6.94e-18
  share planning each quarter             : 0.2600
  mean squared gap, ×1e4                  : 1.5083

  Inattentiveness by the planning cost last seen
     K ×1e4   K/σ²    d, block   d, solved directly   √(2K/σ²)
      4.50    4.50   3          3                3.00
      8.00    8.00   4          4                4.00
     12.50   12.50   5          5                5.00

  The plan, by vintage j, quarters since the last plan
     j    share     price − p*_last   (μj)       mean gap², ×1e4  (σ²j)
     0   0.2600    +0.0000           (+0.0000)    0.000            (0.000)
     1   0.2600    +0.0050           (+0.0050)    1.000            (1.000)
     2   0.2600    +0.0100           (+0.0100)    2.000            (2.000)
     3   0.1516    +0.0150           (+0.0150)    3.000            (3.000)
     4   0.0683    +0.0200           (+0.0200)    4.000            (4.000)

  Response k quarters after a unit innovation in p*
     k    average price
     0   0.260
     1   0.520
     2   0.780
     3   0.932
     4   1.000
     5   1.000
```

Mass is one, and neither redraw moves any to machine precision. The producer plans every 3, 4 or 5
quarters as the cost it last saw is low, middling or high: inattentiveness rises with the planning
cost, as in the paper. The block's choice agrees with the planning problem solved directly over the
date of the next plan, in the driver's `planning_dates`. The costs were chosen so that the paper's
square-root approximation, d ≈ √(2K/σ²), gives 3, 4 and 5 quarters, and both solutions match it at
each cost. The block's dates, whole quarters, do not move under small errors in the cost belief, so
their agreement with the direct solve does not check the beliefs; the assertion that neither redraw moves mass does.

The plan is a path, not a level: at vintage j the producer charges p* at its last plan plus μj, its
rational forecast, exactly in every row shown. Its squared gap is the forecast error σ²j, also exact.
A quarter of producers, 0.26, plan each quarter. No producer goes more than 5 quarters without
planning, so 0.26 of them sit at each of vintages 0 to 2, fewer at 3 and 4, and none older.

The last table builds, from the vintage shares, the response of the average price to a permanent
innovation in p*. A producer passes the innovation through in full at its first plan after it, so the
response is the share of producers that have planned since: 0.26 on impact, rising by 0.26 a
quarter for the next two, since no producer plans again sooner than three quarters after a plan,
then 0.932, and complete four quarters after the innovation.

Relative to the paper:

- The loss is the paper's quadratic approximation with its scale normalised, rather than the
  iso-elastic profit function it solves exactly.
- Time is quarterly and inattentiveness a whole number of quarters. The innovation in p* is ±σ with
  equal odds, matching the random walk's mean and variance.
- The planning cost's three levels and their Markov switching are this block's choice of the paper's
  state-dependent K(s).
- Producers plan within J = 8 quarters; the driver asserts that this bound does not bind.
- The block is one producer type. The paper's aggregation of many producers into a distribution of
  inattentiveness for the economy, and its model of inflation, are the caller's.
- The persistent cost makes successive waits between plans correlated, against the paper's
  Assumption 2(i), so its Proposition 7 does not apply. Separately, the vintage distribution is not
  exponential, and would not be with independent waits either: every wait is 3 to 5 quarters, and
  quarterly dates are whole multiples of one interval, which the paper's setup also excludes.

## Run

```bash
julia --project=. examples/reis/steady_state.jl
```

## References

- Reis (2006), "Inattentive Producers," *Review of Economic Studies* 73(3), 793–821.
- Mankiw and Reis (2002), "Sticky Information versus Sticky Prices: A Proposal to Replace the New
  Keynesian Phillips Curve," *Quarterly Journal of Economics* 117(4), 1295–1328, for the belief redraw
  on stale information.
