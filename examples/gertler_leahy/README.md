# Gertler and Leahy (2008), "A Phillips Curve with an Ss Foundation"

## Mechanism

An intermediate-goods firm sells under CES demand with elasticity ε, produces with labor at
productivity X, and pays a fixed cost b·X^(ε−1) whenever it changes its nominal price.
Productivity moves in bursts: with probability 1 − α a shock arrives and multiplies X by e^ξ,
ξ uniform with density 1/φ and located so that E[e^((ε−1)ξ)] = 1; otherwise X stays where it
was. The firm's state is its normalized price Q = P·X, its price relative to its marginal cost,
whose log a shock moves by ξ. At zero inflation Q moves only when a shock arrives, and then the
firm resets to a target Q* if Q has left the band [Q_L, Q_H] and keeps its price otherwise.
Because the shock is uniform and wide, a firm that keeps its price after a shock lands
uniformly in the band, whatever its price before. This is what gives the paper its Calvo-like
Phillips curve, with the arrival rate 1 − α in place of the frequency of price change.

Profits and the adjustment cost both scale with X^(ε−1), so the paper writes the problem in a
normalized value (its eqs. 3.5–3.6):

```
v̂(Q) = max{ v(Q), max_Q′ v(Q′) − b }
v(Q)  = Q^(−ε)·(Q − W) + β·[ α·v̂(Q) + (1 − α)·E e^((ε−1)ξ)·v̂(Q·e^ξ) ]
```

with W the real wage and P^(ε−1)·Y = 1. The block solves this recursion with the exact profit,
not the quadratic approximation the paper uses for its analytic results.

The block is the firm's problem in the zero-inflation steady state. The real wage, the price
level and the aggregation into the Phillips curve are the caller's. Two parts of the paper's
model act only outside the steady state, so the block leaves them out. The island labor markets
create the real rigidity Ψ = 1/(1 + φ_N·ε), with φ_N the inverse Frisch elasticity, and Ψ
enters only the slope of the Phillips curve. The small decision cost d stops a firm from
reconsidering its price in response to an aggregate shock. In the steady state no firm that
misses a shock wants to adjust anyway, and the expected cost (1 − α)·d does not depend on Q, so
it would only shift V by a constant.

## Chain

```julia
shock ∘ reset ∘ profit ∘ discount
```

over `gap`, the log normalized price ln Q.

| Stage | Role |
|---|---|
| `MarkovStage` (`:gap`) | The kernel α·I + (1 − α)·K, with K the uniform shock weighted by e^((ε−1)ξ) and integrated over each grid cell. |
| `ArgmaxStage` (`:gap`) | Keeping the price is free, and moving to any other gap costs b. |
| `UtilityStage` | The profit Q^(−ε)·(Q − W). |
| `TimeDiscountingStage` | Discounts by β. |

The weight e^((ε−1)ξ) is the paper's own. In the normalized value it multiplies the value after
a shock, and the paper places the shock so that the weight averages one. K is therefore a
stochastic kernel, and the same kernel can value the shock and move the mass. The mass it moves
is the distribution of normalized prices weighted by X^(ε−1), the measure that the price index
P^(1−ε) = ∫∫ Q^(1−ε)·X^(ε−1) aggregates. The total of this weighted measure is conserved
because the weight averages one. A count of firms would move by the unweighted uniform. The
driver gets the headcount frequency from the band instead: a firm hit by a shock keeps its
price with probability equal to the band's width over φ, whatever its price before.

## Results

The paper's calibration (its Table 1): β = 0.99, ε = 11, α = 0.4594, φ = 0.254, b = 0.01 of
output, W = (ε − 1)/ε, a grid of 141 log gaps on [−0.20, 0.15].

```
  ΣΛ (mass conserved)          = 1.0000000000
  target gap ln Q*             = +0.0000
  band [ln Q_L, ln Q_H]        = [-0.0300, +0.0350]   (quadratic ±ω = ±0.0330)
  mass outside the band        = 0.00e+00
  adjust | shock (headcount)   = 0.7343   (paper 0.74)
  frequency of price change    = 0.3969   (paper 0.40)
  same, weighted by X^(ε−1)    = 0.3923
  price index ∫Q^(1−ε)         = 0.988218
  mean gap                     = +0.0017
  Phillips slope λ, φ_N = 0, 1 = 0.642, 0.053   (paper .642, .053)
  Calvo slope at θ = 0.603      = 0.265, 0.022   (paper .271, .023)
```

The band is the paper's. Its quadratic approximation gives ±3.3 percent. With the exact profit
the paper reports a lower trigger of 2.97 percent and an upper trigger of 3.77 percent, and the
block finds the last kept gaps at −3.0 and +3.5 percent, each within one grid step (0.25
percent) of those triggers. The band is wider above the target because profit falls off more
slowly when the price is too high than when it is too low. No mass sits outside the band at
the end of a period, so only firms hit by a shock adjust. A shocked firm adjusts with
probability 0.73, and prices change at a quarterly rate of 0.40, the frequency the paper
calibrates to. The price index puts the price level 0.12 percent above the frictionless target
(ln 0.9882/(1 − ε)), about ω², as a second-order term should be; the caller's equilibrium would
move the real wage to bring it to one. With the arrival rate in the
slope, the Phillips curve is more than twice as steep as Calvo's at the same frequency of price
change. This is the selection effect: the firms that keep their prices after a shock are
already close to the target. The real rigidity at φ_N = 1 flattens both slopes about twelvefold.

## Run

```bash
julia --project=. examples/gertler_leahy/steady_state.jl
```
