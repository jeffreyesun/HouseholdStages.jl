# Constantinides and Duffie (1996) — the household's trading problem

George M. Constantinides and Darrell Duffie, "Asset Pricing with Heterogeneous Consumers", *Journal
of Political Economy* 104(2), 1996, 219–240 ([scan](https://web.stanford.edu/~duffie/jstorlinks/dc.pdf)).

## Mechanism

Infinitely lived households with CRRA utility (risk aversion α, discount factor β = e^{−ρ}) trade a
stock and a riskless bond. Household i's labor income is

```
I_it = δ_it·C_t − D_t,        δ_it = exp(Σ_{s≤t} (η_is·y_s − y_s²/2)),   η_is iid N(0, 1),
```

with C_t aggregate consumption and D_t the stock's dividend. The household's share δ_it takes a
permanent shock each period, and the shock's cross-sectional variance y² moves with the aggregate
state. The paper takes the prices as given and builds y from them:

```
y_{t+1}² = 2/(α(α+1)) · (log M_{t+1} − log β + α·log(C_{t+1}/C_t)),
```

with M the discount factor pricing the assets. At these prices no trade is an equilibrium: each
household keeps its one share, holds no bonds and consumes δ_it·C_t. Where y² is high in
recessions, M is high in recessions, and stocks, which do badly then, earn a premium that the
representative agent's kernel β·g^{−α} does not explain.

The block is the household's problem at those prices. Holding one share hedges the −D_t in its
income exactly. In holdings net of that share, the household has income δ_it·C_t and nothing else.
This rewriting is exact and drops no part of the problem. The problem is then homogeneous in
permanent income δ_it·C_t, and in ratios to it,

```
v(m) = max_{a ≥ 0, θ}  u(m − a) + β·E[(gψ)^{1−α} · v(m')],
m'   = 1 + (R_f + θ·(R_s − R_f))·a / (gψ),        ψ = exp(η·y − y²/2),
```

with m cash on hand, a net saving, θ its stock share and g aggregate growth. The no-trade point is
m = 1, a = 0. With ψ unbounded below, a household that borrowed could end up owing more than any
future income, so a ≥ 0 is the model's natural borrowing limit. It is the grid's lower edge.

## What is and is not stationary

The levels are not stationary. log δ_it is a random walk, so the cross-section of permanent income
spreads without bound, and so does wealth in levels. The ratio m is stationary. The no-trade point
is absorbing: a household at m = 1 consumes its income, saves nothing and returns to m = 1 whatever
its shock. The interest rate is the one at which a household with no buffer is content to hold
none, so it is low. A household with a buffer needs less insurance, finds saving at that rate
unattractive, and spends its wealth down relative to permanent income. This is the same mechanism as
Szeidl's (2013) impatience condition, though his theorem's assumptions, a transitory shock with a
density among them, do not hold here. The stationary distribution is the point mass at m = 1, the
paper's equilibrium. In the model m − 1 shrinks toward zero only asymptotically, and on the grid
the mass above m = 1 also decays geometrically; but each period the grid puts some mass exactly on
the node m = 1, which the model never does. The driver finds the point mass from a uniform
cross-section and again from one with all its mass at m = 4.

The block is for the steady state, not for Jacobians or impulse responses. The steady state sits on
the kink at a = 0, where derivatives in prices are one-sided. y is a function of the prices, so a
Jacobian in R_f or R_s taken through this block would hold income risk fixed where the paper moves
it. And at a ≈ 0 every stock share does equally well, so the share's argmax ties there.

## Chain

```julia
hh = savings ∘ share ∘ draw ∘ reweight ∘ returns ∘ forget_share ∘ forget_draw
```

over normalised cash on hand. Within the period the block adds two axes: `θ`, a grid of stock
shares, and `s`, the joint nodes of the aggregate state and η.

| Stage | Exported stage | Role |
|---|---|---|
| savings | `ConsumptionSavingsStage` (`:wealth`) | Consume and carry a ≥ 0 forward, CRRA α. Carries mass, consumption and mean cash on hand. |
| share | `ArgmaxStage` (`:θ`, one level to 41) | The stock share θ ∈ [−1, 3], chosen at a against next period's value. |
| draw | `MarkovStage` (`:s`, one level to 18) | The aggregate state and η: two iid states by a 9-node Gauss–Hermite rule. |
| reweight | `PointwiseScaleStage` | V by (gψ)^{1−α}, Λ by 1: the CRRA normalisation, as in [`carroll_buffer_stock`](../carroll_buffer_stock/). |
| returns | `WealthChangeStage` | a ↦ 1 + (R_f + θ·(R_s − R_f))·a/(gψ). |
| forget_share | `ForgetfulSumStage` (`:θ`) | Drops the share. |
| forget_draw | `ForgetfulSumStage` (`:s`) | Drops the draw's node. |

The share stays on the cell through the draw, so one choice faces the stock return, aggregate
growth and the household's own shock together. Their correlation is the paper's mechanism, so the
draw is joint.

## Narrowings

- The aggregate state is iid with two values, boom and recession. The paper allows any aggregate
  process. An iid state keeps the household's state to m alone. A Markov state would add an axis.
- The assets are one stock and a one-period bond. The paper allows several securities and bonds of
  several maturities.
- η is drawn on a 9-node Gauss–Hermite rule. On the rule ψ is bounded below, so a little borrowing
  would be safe. The grid keeps the limit a ≥ 0 of the normal shock.
- The share lies on a grid of step 0.1 on [−1, 3]. The bounds lie well outside the shares a
  household with positive saving chooses.
- Cash on hand is truncated at m = 12.

Nothing is added to the model: households do not die, and no transitory shock or other income
enters.

## Results

The paper has no calibration. The prices here are annual and chosen for illustration: α = 4,
β = 0.90, R_f = 1.02, a stock return of 1.20 in booms and 0.90 in recessions, and aggregate growth
of 1.04 and 1.00, each state with probability one half. The block backs out y in each state.

```
income dispersion y by state: [0.0439, 0.1637];  equity premium 0.0300
no-trade Euler residuals: bond -1.59e-14, stock -1.42e-14
ΣΛ = 1.0000000000;  mass at m = 1: 0.999991;  mean m = 1.000001
at m = 1: consumption 1.000000, net saving 0.000000
VFI iters = 219, Λ iters = 202 from uniform, 192 from m = 4 (mass at m = 1: 0.999992)
```

- The dispersion of permanent income shocks is 4.4% in booms and 16.4% in recessions. These
  numbers make the 3% equity premium an equilibrium with no trade.
- At these prices the household's Euler equations for both assets hold at no trade on the block's
  own nodes, to within rounding.
- Mass is conserved. The stationary distribution puts all but about 1e-5 of its mass at m = 1, and
  that remainder is the tolerance of the Λ iteration. The household there consumes exactly its
  income.
- Starting with all mass at m = 4, the cross-section returns to the same point mass.

Off the steady state, the block's policy just above m = 1 carries a numerical artifact. In the model
consumption there is smooth and monotone in cash on hand. On the grid, consumption drops once, at
the first node or two past the kink at m = 1, where the borrowing limit stops binding; the drop comes
from the cash-on-hand grid at the kink, halves each time that grid is doubled, and is there with the
stock share held fixed.

## Run

```bash
julia --project=. examples/constantinides_duffie/steady_state.jl
```

The driver takes about twenty seconds, almost all of it compilation.
