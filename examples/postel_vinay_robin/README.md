# Postel-Vinay and Robin (2002) — equilibrium wage dispersion with worker and employer heterogeneity

## Mechanism

A worker employed at a firm of productivity `p` is paid a wage `φ(p, q)` that depends on `p` and on
`q`, the productivity of the best rival employer that has bid for it. Each period an employed worker
loses its job with probability `δ`; then it receives an outside bid with probability `λ1` (`λ0` when
unemployed) from a firm `p'` drawn from `F`. The incumbent and the poacher bid in a Bertrand auction:
if `p' > p` the worker moves and its old employer becomes the rival, `(p, q) → (p', p)`; if
`q < p' ≤ p` the worker stays and its wage rises to beat the bid, `(p, q) → (p, p')`; otherwise
nothing changes. Wages therefore rise through counteroffers as well as through moves. Unemployment is
the bottom level `b` of both axes. The mobility is the auction's outcome rather than a choice the
worker weighs, so the block values the ladder through transitions. The wage schedule is the
caller's, handed to the block in `env` as plain data, and set by an outer fixed point the way a
price is (`solve_wages` in `steady_state.jl`): solve the block's value `V` at the schedule, move each
wage `φ(p, q)` by `1 − β(1−δ)` times the gap `V(q, q) − V(p, q)`, and repeat until a worker's value
equals the value of its rival paying it full productivity. The diagonal `φ(p, p) = p` and the
unemployed's `b` stay fixed.

## Chain

```
UtilityStage(φ(p,q)) ∘ TimeDiscountingStage(β) ∘ MarkovStage(:p) ∘ MarkovStage(:q) ∘ MarkovStage(:offer) ∘ MarkovStage(:q) ∘ MarkovStage(:p) ∘ ForgetfulSumStage(:offer)
```

| Stage | Role |
|---|---|
| `UtilityStage` | Flow income: the wage `φ(p, q)` read from `env`, or `b` when unemployed (risk neutral). |
| `TimeDiscountingStage` | Discounts the continuation by `β`. |
| `MarkovStage(:p)` | Separation: every firm level falls to unemployment with probability `δ`. |
| `MarkovStage(:q)` | An unemployed worker's rival is unemployment itself. |
| `MarkovStage(:offer)` | Grows the auxiliary `:offer` axis from (none) to (none, p_1 … p_K): a bid from a firm drawn from `F`, with probability `λ0` or `λ1` by employment status. |
| `MarkovStage(:q)` | The rival becomes `max(q, min(p, p'))`. |
| `MarkovStage(:p)` | The employer becomes `max(p, p')`. |
| `ForgetfulSumStage` | Collapses `:offer`. |

## Results

Baseline `β = 0.95`, `b = 0.40`, `δ = 0.05`, `λ0 = 0.45`, `λ1 = 0.05`, firm productivities
log-normal (median 1, log-scale 0.3) on 20 points in `[0.5, 2]`:

```
  wage iterations = 122, VFI iters = 1, Λ iters = 136
  ΣΛ                        = 1.00000000
  unemployment              = 0.0576
  mean wage of employed     = 0.5436
  mean productivity         = 1.1533
  wage share of output      = 0.4713
  max |V(p,q) − V(q,q)|     = 9.94e-09
  max |V(q,q) − Ŵ(q)|       = 4.38e-08
  job-to-job move rate      = 0.0169 per period
  counteroffer raise rate   = 0.0192 per period
  share of moves with a cut = 0.0719
  wage ≤ productivity       = true
  wage rises with the rival = true
```

The properties checked: the wage schedule converges in 122 outer iterations to one under which every
employed worker's solved value equals its rival's full-surplus value, `V(p, q) = V(q, q)`, to
9.9e-9, whatever firm it is at; that rival value matches the closed form
`Ŵ(q) = (q + βδU)/(1 − β(1−δ))`, `U = b/(1−β)`, to 4.4e-8; the wage rises with the rival at every
firm and never exceeds productivity; counteroffer raises are as frequent as job-to-job moves; and
7% of moves cut the wage, as workers accept less to join a more productive firm whose future
counteroffers are worth more.

Relative to the paper: workers are homogeneous (no worker ability), time is discrete, and the
firm distribution is fixed (partial equilibrium).

Run, from `HouseholdStages/`:

```
julia --project=. examples/postel_vinay_robin/steady_state.jl
```
