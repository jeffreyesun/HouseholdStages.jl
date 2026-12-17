# Banks on islands and the interbank market — Gertler and Kiyotaki (2010)

## Mechanism

A risk-neutral banker with net worth `n` runs a bank on an island that either has an investment
opportunity (probability `π_i`, redrawn every quarter) or not. Loans to local firms earn `R_kI` on
an investing island and `R_kN` elsewhere. Before learning its island the bank raises deposits
`x_d·n` at `R`; after, it borrows `x_b·n` in the interbank market at `R_b`. Net worth moves by the
levered return `R_n = R_k + (R_k − R)·x_d + (R_k − R_b)·x_b`. The banker can divert a share `θ` of
its loans, less the share `ω` of interbank funding that lending banks can recover, so a balance
sheet is feasible only when the bank's franchise value covers what it could divert:

    V_h(n) ≥ θ·(1 + x_d + (1−ω)·x_b)·n,

with `V_h` the value of a banker on island `h`. A banker survives each quarter with probability
`σ`, an exiting banker pays out its net worth, and new bankers enter at the startup net worth
`n0`. Value is linear in `n`, so the constraint is a cap `V_h/(θ·n)` on divertable assets per
unit of net worth, one number per island. The block takes the two caps from `env`, and the
caller closes the constraint by reading `V_h/n` off the solved `V`, as in
[gertler_karadi](../gertler_karadi/). With `ω = 1` and equal returns the islands are the
Gertler–Karadi bank; with `ω < 1` interbank funding is constrained, investing-island loans earn
more than the interbank rate, and the franchise values of the two islands separate. The returns
and the clearing of the interbank market are the caller's (partial equilibrium).

## Chain

```
choose_interbank ∘ gate ∘ ret ∘ forget_interbank ∘ forget_deposits ∘
    discount ∘ exit ∘ entry ∘ choose_deposits ∘ island_draw
```

| Stage | Library stage | Role |
|---|---|---|
| choose_interbank | `ArgmaxStage` on `:interbank` (grows 1 → K_b) | With the island known and deposits held, choose interbank borrowing `x_b`. |
| gate | `BorrowingConstraintStage` | Rules out each `(x_d, x_b)` whose divertable assets `1 + x_d + (1−ω)·x_b` exceed the island's cap in `env`. |
| ret | `WealthChangeStage` on `:wealth` | `n ↦ R_n·n` at the island's returns; carries the by-island balance-sheet moments. |
| forget_interbank | `ForgetfulSumStage` on `:interbank` | Collapses the interbank choice. |
| forget_deposits | `ForgetfulSumStage` on `:deposits` | Collapses the deposit choice. |
| discount | `TimeDiscountingStage` | Discounts by `β`. |
| exit | `ExogenousExit` | Survival `σ`; an exiting banker's value is its net worth. |
| entry | `EntryStage` | New bankers, mass `1 − σ`, at `n0`. |
| choose_deposits | `ArgmaxStage` on `:deposits` (grows 1 → K_d) | Choose the deposit ratio `x_d` before the island is known. |
| island_draw | `MarkovStage` on `:island` | The i.i.d. investment-opportunity draw for next quarter. |

The island draw comes last, so the block starts at the interbank choice and the solved `V` is
indexed by the island a banker stands on and the deposits it holds; `V/n` per island is read
straight off it. The outer loop in `steady_state.jl` sets each island's cap to `V_h/(θ·n)`,
with `V_h/n` read at the deposit ratio bankers choose, starting from the caps of a bank worth its
net worth (`V_h/n = 1`), until the caps settle.

## Results

Quarterly calibration: `β = 0.99` (`R = 1/β`), `σ = 0.972`, `θ = 0.383`, `π_i = 0.25`, `n0 = 1`;
deposit ratios on a grid of step 0.05 up to 4.5, interbank ratios of step 0.05 up to 1.5, 61
log-spaced net-worth points. The frictionless case sets `ω = 1` and every loan return and `R_b`
100 basis points a year above deposits. The frictional case sets `ω = 0.5`, `R_b = R_kN` 80 basis
points above deposits and `R_kI` 160, the same expected spread.

| | frictionless, investing | frictionless, non-investing | frictional, investing | frictional, non-investing |
|---|---|---|---|---|
| `V/n` | 1.528 | 1.528 | 1.541 | 1.529 |
| leverage, loans / `n` | 3.950 | 3.950 | 4.050 | 3.950 |
| deposits / `n` | 2.950 | 2.950 | 2.950 | 2.950 |
| interbank borrowing / `n` | 0.000 | 0.000 | 0.100 | 0.000 |
| cap on divertable assets / `n` | 3.9900 | 3.9900 | 4.0244 | 3.9926 |

The ex-ante `V/n` before the island draw is 1.5282 (frictionless) and 1.5322 (frictional); the
caps settle after 12 and 8 passes; ΣΛ = 1.00000000 in both cases, a quarter of banks on
investing islands, mean net worth 3.196 and 3.210.

The property checked: with a frictionless interbank market the two islands coincide in `V/n` and
leverage, and the incentive constraint binds to the deposit grid: `θ·φ ≤ V/n < θ·(φ + 0.05)` at
the chosen leverage `φ = 3.95`. The Gertler–Karadi closed form, the smaller root of
`θφ = β[(1−σ) + σθφ](R + sφ)`, is 4.038, 0.088 (1.8 deposit steps) above the grid leverage. With
friction, investing-island banks borrow in the interbank market only as far as their cap allows
(0.10 of net worth), and their franchise value exceeds the non-investing islands' by 0.012 per
unit of net worth: the spread across islands that an interbank disruption opens. The interbank
position is indeterminate in the frictionless case, where it changes neither the return nor the
constraint; the argmax reports zero.

## Relative to the paper

Partial equilibrium: the returns `R, R_b, R_kI, R_kN` are fixed by the caller, the interbank
market is not cleared, and asset prices `Q` are constant. Interbank lending is folded into the
non-investing banks' loans at `R_kN = R_b`. Leverage choices sit on discrete grids. The cap on
each island is the franchise value at the balance sheet bankers choose, not at each candidate
balance sheet: the stages have no constraint that reads the continuation value of the cell being
gated. Since value is linear in `n` the two agree at the fixed point, but on a discrete grid the
iteration from below stops at the first leverage whose next grid step the cap excludes, which is
why the grid leverage sits below the closed form by more than one step.

```bash
julia --project=. examples/gertler_kiyotaki/steady_state.jl
```

About 80 seconds, most of it compilation.
