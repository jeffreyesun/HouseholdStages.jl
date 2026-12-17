# Cooley and Quadrini (2001) — financial frictions and firm dynamics

## Mechanism

A firm enters small, with net worth e and a persistent productivity z. Each period it chooses next
period's capital k' and debt b' together. Debt is riskless because collateral caps it,
(1+r)·b' ≤ θ·(1−δ)·k'; equity is costly, because a negative payout d = e − k' + b' − c_f is raised
as new shares at proportional cost φ. Shareholders discount at β < 1/(1+r), so firms borrow to
the cap and pay out what they cannot invest well. A firm with little net worth relative to its
efficient scale retains its earnings and grows; a large one pays dividends. The fixed operating
cost c_f makes continuing worth less than liquidating (which pays out e) for unproductive firms,
and the issuance cost makes that margin bind first for small ones. Firms also exit at an
exogenous rate ξ, and a unit mass of entrants arrives each period at net worth e_0 with z drawn
from its invariant distribution, so a stationary size–age distribution exists.

The state is (e, z): capital and debt reach next period only through
e' = z'·k'^α + (1−δ)·k' − (1+r)·b', so net worth summarises the past exactly. The choice of
(k', b') moves capital and debt at once; it is routed onto an auxiliary plan axis, one level per
(k', b') pair (60 capital levels × 5 borrowing shares of the cap), and summed away once e' is
formed. Prices and the entrant mass are fixed (partial equilibrium).

The debt margin is degenerate. Debt is riskless and β(1+r) < 1, so a dollar borrowed is worth more
now than its repayment is worth later, and 99.4% of continuing firms take the top borrowing share:
leverage b'/k' is 0.606, the cap. The plan menu is two-dimensional, but the choice that varies
across firms is capital k' alone, with debt following it at the cap.

Relative to the paper: Cooley and Quadrini price debt for default risk, which is what gives their
firms an interior leverage choice that varies with size; here a collateral cap replaces the default
premium, so leverage does not vary with size or age. Costly equity alone still makes growth and
exit depend on net worth, which is the mechanism the results check. The equity cost is proportional
and the equilibrium is partial.

## Chain

```
entry ∘ exog ∘ endog ∘ choose ∘ discount ∘ shock ∘ produce ∘ forget
= EntryStage ∘ ExogenousExit ∘ EndogenousExit ∘ ArgmaxStage(:plan) ∘ TimeDiscountingStage
    ∘ MarkovStage(:z) ∘ WealthChangeStage(:e) ∘ ForgetfulSumStage(:plan)
```

| Stage | Role |
|---|---|
| `EntryStage` | Adds the entrants: mass M at net worth e_0, z from its invariant distribution. |
| `ExogenousExit` | A share ξ exits each period and is paid its net worth e. |
| `EndogenousExit` | The firm liquidates, receiving e, when that beats continuing. |
| `ArgmaxStage` | Picks the plan (k', b'); the reward is the payout d, scaled by 1+φ when negative. |
| `TimeDiscountingStage` | Discounts the continuation by β. |
| `MarkovStage` | Draws next period's productivity z'. |
| `WealthChangeStage` | Sets net worth to e' = z'·k'^α + (1−δ)·k' − (1+r)·b'. |
| `ForgetfulSumStage` | Sums the plan axis away. |

## Results

Calibration: α = 0.5, δ = 0.10, r = 0.04, β = 0.94, θ = 0.7, φ = 1.0, c_f = 1.0, ξ = 0.02,
e_0 = 0.3; log z is AR(1) with ρ = 0.95, σ = 0.10 on 7 states; 80 net-worth nodes.

The stationary firm mass is 31.44 for an entrant mass of 1, so the exit rate is 3.18% (2% of it
exogenous); the reported averages divide by that mass, and the normalised distribution sums to
1.00000000. Mean net worth is 8.32, mean capital 14.43, leverage b'/k' 0.606 against a cap of
0.606, 99.4% of continuing firms borrow at the cap, and 11.2% issue equity in a given period.

Growth and exit by size are read by pushing a single firm, a population of firms, or a cohort,
through the solved block with its own forward sweep. Splitting firms at median net worth within each
productivity level, a half's exit rate is that of the half's population pushed one period, and its
capital growth the continuers' average of each firm's:

| z | share of firms | exit, small | exit, large | capital growth, small | capital growth, large |
|---|---|---|---|---|---|
| 0.456 | 0.001 | 1.0000 | 1.0000 | — | — |
| 0.593 | 0.026 | 0.6553 | 0.0200 | 0.0693 | −0.0198 |
| 0.770 | 0.210 | 0.0200 | 0.0200 | 0.0251 | −0.0223 |
| 1.000 | 0.345 | 0.0200 | 0.0200 | 0.0931 | 0.0029 |
| 1.299 | 0.281 | 0.0200 | 0.0200 | 0.0769 | −0.0153 |
| 1.687 | 0.117 | 0.0200 | 0.0200 | 0.0545 | −0.0401 |
| 2.191 | 0.020 | 0.0200 | 0.0200 | 0.0167 | −0.0553 |
| all | 1.000 | 0.0383 | 0.0200 | 0.0605 | −0.0027 |

Conditional on productivity, small firms grow faster at all 6 productivity levels where firms
survive, and exit at least as often at every level; at the lowest level every firm liquidates.
Endogenous exit binds at the two lowest levels; at z = 0.593 small firms exit at 0.655 against
0.020 for large ones. The calibration uses persistent productivity (ρ = 0.95) because the growth
ordering is fragile at the level just above the liquidation threshold: with less persistent or
more volatile shocks it can reverse there, and this run does not test other calibrations.

An entrant cohort grows fast while young and its growth dies out with age: capital growth is 0.43
from age 0 to 1, 0.27 from 2 to 3, 0.03 from 5 to 6, and 0.002 from 15 to 16. Exit is highest on
entry (12.7%, entrants that draw one of the two lowest productivity levels), 3.2% at age 1, and
settles near 2.75%.

The run takes about a minute, most of it compilation.

```
julia --project=. examples/cooley_quadrini/steady_state.jl
```
