# Lagos and Wright (2005), "A Unified Framework for Monetary Theory and Policy Analysis"

## Mechanism

Each period has two markets. In the decentralised market (DM) agents meet at random and trade
a special good. With probability ασ an agent wants the good and meets someone who can make it,
and with probability ασ it is the one who can make it. There is no credit, so buyers pay with
money. Generalised Nash bargaining with buyer power θ sets the quantity q and the real payment
d, with DM utility u(q) and cost c(q). In the centralised market (CM) every agent consumes X,
works H at linear disutility and chooses the money it carries into the next DM. Money grows at
the gross rate γ through lump-sum transfers. Measured in real balances z at this period's price,

```
W(z) = U(X*) − X* + z + T + max_{z′} [ −γ·z′ + β·V(z′) ],     T = (γ − 1)·Z,
V(z) = ασ·[ u(q(z)) + W(z − d(z)) ] + ασ·[ −c(q(Z)) + W(z + d(Z)) ] + (1 − 2ασ)·W(z).
```

Quasi-linearity makes W linear in z. This does two things. First, the choice of z′ does not
depend on z, so everyone leaves the CM with the same balances and the distribution entering the
DM is degenerate. Second, each party's surplus is linear in the payment, so the bargain is the
static problem max [u(q) − d]^θ·[d − c(q)]^(1−θ) subject to d ≤ z. Its solution depends on the
buyer's balances alone. When z ≥ g(q*), the buyer gets q* and pays g(q*). Otherwise it pays all
of z and gets the q with g(q) = z, where

```
g(q) = [θ·c(q)·u′(q) + (1 − θ)·u(q)·c′(q)] / [θ·u′(q) + (1 − θ)·c′(q)].
```

In a steady state the quantity meets i = ασ·[u′(q)/g′(q) − 1] at the nominal rate
i = (γ − β)/β. Inflation taxes money and lowers q. When θ < 1 the seller takes part of the return
on the buyer's money, which is a holdup on money demand. Then q is below q* even under the
Friedman rule, and inflation costs more.

## Chain

```julia
meet ∘ trade ∘ pay ∘ close ∘ rebalance ∘ discount
```

over `(wealth, role)`. `wealth` is real balances. `role` is `(:idle, :buyer, :seller)` in the DM
and the single level `:idle` in the CM.

| Stage | Role |
|---|---|
| `MarkovStage` (`:role`) | The DM meeting: buyer and seller each with probability ασ, idle otherwise. |
| `UtilityStage` | A buyer gets u(q(z)), and a seller pays c(q(Z)), Z being its partner's balances. |
| `WealthChangeStage` | A buyer's balances fall by d(z), and a seller's rise by d(Z). |
| `ForgetfulSumStage` (`:role`) | The DM is over. |
| `ContinuousArgmaxStage` (`:wealth`) | The CM, with payoff z + T − γ·z′ + U(X*) − X* on the move z → z′. Labour absorbs whatever z′ − z is, so the payoff is not masked. |
| `TimeDiscountingStage` | Discounts by β. |

The block carries `Z_held = ∫ z dΛ` at its end, the balances taken into the next DM.

The block composes exported stages only. The bargaining terms (q(z), d(z)) are the paper's own
closed form, written as functions in `model.jl` and read by the closures of `UtilityStage` and
`WealthChangeStage`. That is exact rather than a stand-in, because linearity of W makes the
bargain static: no continuation value enters the Nash product. A seller's partner holds the
aggregate Z, which the block reads from `env`. The degenerate distribution is not imposed, since
the block solves the CM choice cell by cell. `steady_state.jl` reads the degeneracy off Λ.

## Results

`steady_state.jl` finds Z with the block holding Z into the DM. Because z′ does not depend on Z,
this settles on the second solve. The parameters are illustrative, not the paper's calibration:
β = 0.97, α = 1, σ = 0.5, u(q) = [(q + b)^(1−η) − b^(1−η)]/(1 − η) with η = 0.3 and b = 1e−4,
c(q) = q (so q* = 1 − b) and U(X) = B·log X with B = 2.

```
Lagos–Wright steady state (β = 0.97, ασ = 0.50, θ = 1.00, η = 0.30, γ = 1.050, i = 0.0825)
  ΣΛ (total mass)                     : 1.0000000000
  mass within one node of Z            : 1.0000000000
  real balances Z                      : 0.601063 (q* costs 0.999900)
  DM quantity q: block / FOC / q*      : 0.601063 / 0.601043 / 0.999900
  welfare (1−β)·∫V dΛ / closed form    : -0.415143 / -0.415143
  least CM labour, a seller's B − d(Z) : 1.398937

  θ     γ−1     i        Z         q block   q FOC     |gap|      welfare cost
  1.00  0.000  0.0309   0.81860   0.81860   0.81858  1.42e-05   0.107%
  1.00  0.020  0.0515   0.72096   0.72096   0.72094  1.63e-05   0.267%
  1.00  0.050  0.0825   0.60106   0.60106   0.60104  2.01e-05   0.584%
  1.00  0.100  0.1340   0.45305   0.45305   0.45303  2.18e-05   1.211%
  0.50  0.000  0.0309   0.66846   0.49946   0.49944  1.57e-05   0.848%
  0.50  0.020  0.0515   0.53040   0.38279   0.38278  7.29e-06   1.515%
  0.50  0.050  0.0825   0.38619   0.26655   0.26653  1.54e-05   2.469%
  0.50  0.100  0.1340   0.24234   0.15760   0.15757  3.16e-05   3.781%
```

Mass is conserved at one, and all of it sits on the two grid nodes bracketing Z, which is the
degenerate distribution of the paper. The block's quantity meets the first-order condition to
about 2e−5, which is the error of placing z′ between grid nodes. The block's value averaged over
Λ, times 1 − β, equals the closed-form welfare ασ·[u(q) − c(q)] + U(X*) − X*. This holds because
the DM's payments and the CM's transfer net out of the average. Every agent works a positive amount
in the CM, as the paper assumes, and the seller, who arrives richest, works least.

Inflation lowers real balances, the DM quantity and welfare. The welfare cost is the share of both
goods agents would give up at the Friedman rule's allocation to be indifferent. At 10% inflation
it is 1.2% with θ = 1 and 3.8% with θ = 0.5. The cost is three times as large under bargaining, as
in the paper, because of the holdup. With θ = 0.5 a buyer pays the seller more than its cost of
producing q, so Z exceeds q.

Relative to the paper: double-coincidence meetings (its δ) are left out. They are barter, which
moves no money and adds a constant to V. The cost is linear, c(q) = q. The parameters are
illustrative, so the welfare costs are not the paper's figures. The paper's constraint H ≥ 0 is
not imposed. The driver checks it instead.

## Run

```bash
julia --project=. examples/lagos_wright/steady_state.jl
```

## References

- Lagos and Wright (2005), "A Unified Framework for Monetary Theory and Policy Analysis," *JPE* 113(3), 463–484.
