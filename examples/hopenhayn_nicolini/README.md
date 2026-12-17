# Hopenhayn and Nicolini (1997), "Optimal Unemployment Insurance"

## Mechanism

A risk-averse worker who cannot save or borrow is unemployed. Each week it consumes what the
insurance agency gives it and chooses a search effort a ≥ 0 that the agency cannot see. With
probability p(a) = 1 − exp(−r·a) it finds a job at wage w, starting the next week and lasting
forever. Period utility is u(c) − a, with u(c) = c^(1−σ)/(1−σ). Generous benefits insure the
worker but weaken its incentive to search. The agency therefore conditions what it pays on how
long the spell has lasted. In the paper's contract it also levies a permanent tax on the wage
once the worker is reemployed, and the tax depends on how long the spell lasted.

Facing a contract of benefits b_d in week d of a spell and a tax τ_d on a job found in week d,
the worker solves

```
U_d = u(b_d) − a + β·[ p(a)·E_d + (1 − p(a))·U_{d+1} ],    E_d = u(w − τ_d)/(1 − β),
```

and sets β·p′(a)·(E_d − U_{d+1}) = 1 when its effort is positive. The agency delivers a promised
utility V at least cost, choosing effort, consumption and the continuation values U after another
week of search and E after a job:

```
C(V) = min c + β·[ (1 − p(a))·C(U) + p(a)·W(E) ],    W(E) = (u⁻¹((1 − β)·E) − w)/(1 − β),
  s.t. V = u(c) − a + β·[ p(a)·E + (1 − p(a))·U ],   β·p′(a)·(E − U) = 1.
```

Without the tax, E is fixed at u(w)/(1 − β), which is the problem of Shavell and Weiss (1979).

The block is the worker's problem under a given contract, read from `env`. The agency's
recursion in promised utility is the caller's: `steady_state.jl` solves it, walks the optimal
contract forward, and hands that contract to the block. The block then chooses its own effort.
The contract is incentive compatible exactly when the block's effort, value and cost reproduce
the agency's.

## Chain

```julia
turnover ∘ arrive ∘ consume ∘ search ∘ clock ∘ discount
```

over `(spell, status)`. `spell` runs over weeks 1 to 104, and the last level absorbs. `status` is
`(:unemp, :emp)`. An employed worker's `spell` is the week its job was found in, which fixes its tax.

| Stage | Role |
|---|---|
| `PointwiseScaleStage` | A share 1 − β of every cell leaves the population. V is left alone, so the worker's problem is untouched. |
| `EntryStage` | The same mass 1 − β arrives in week 1 of a spell. Carries no moments. |
| `UtilityStage` | u(b[spell]) when unemployed, u(w − τ[spell]) when employed. Carries the unemployment rate and the agency's net spending. |
| `MixingStage` (`:status`) | The unemployed choose the job-finding probability p, a lottery between a job and another week of search, at the effort −log(1 − p)/r it requires. The employed rows of the two kernels coincide, so their choice is degenerate. |
| `MarkovStage` (`:spell`) | An unemployed worker's week advances, and an employed worker's stays. |
| `TimeDiscountingStage` | Discounts by β. |

The block chooses p rather than a. This is the same problem, since a = −log(1 − p)/r, and its
first-order condition p = 1 − 1/(r·β·(E_d − U_{d+1})) is the paper's. The block uses `MixingStage`
rather than `SearchMatchingStage`. The latter prices p by (1 − p)·log(1 − p) + p, whose marginal
cost is linear in effort. That is a quadratic disutility of effort, not the paper's linear one.

The turnover and the arrivals give the block a stationary population of one. Its cross-section is
a cohort of newly unemployed workers, each week weighted by β^t. The stationary net spending is
therefore (1 − β) times the expected discounted cost of one worker's contract. This is the cost
the agency minimizes, so the block measures it directly.

## Results

The paper's parameters, as restated in Ljungqvist and Sargent (2012, ch. 22): a week per period,
β = 0.999, σ = 0.5, w = 100. The efficiency r is set so that a worker with no benefit finds a job
with probability 0.1 a week. The benchmark pays half the wage for 26 weeks and nothing after.
Each optimal contract delivers the benchmark's value to a newly unemployed worker.

```
Autarky: r = 3.4314e-04, V_aut = 16758.70, effort = 307.0, job-finding = 0.100

Benchmark: 50% of the wage for 26 weeks, no tax
  V(week 1) = 16912.19, expected spell = 14.44 weeks, cost = 644.31, ΣΛ = 1.0000000000
  job-finding by week [1, 13, 26, 27, 52, 78]: 0.0559 0.0679 0.1000 0.1000 0.1000 0.1000

Optimal contract, with the tax after reemployment (the paper's):
  cost: agency C(V0) = 352.49, worker block 352.72, 45.3% below the benchmark's 644.31
  week   b/w      τ/w      job-finding
     1   0.9885  -0.0024   0.0655
    13   0.9768  +0.0093   0.0657
    26   0.9642  +0.0220   0.0660
    27   0.9632  +0.0230   0.0661
    52   0.9390  +0.0474   0.0666
    78   0.9137  +0.0727   0.0672
  worker block: V(week 1) = 16912.19 (agency 16912.19)
  max |p*_block − p_agency| = 2.75e-12, expected spell = 15.20 weeks, ΣΛ = 1.0000000000

Optimal contract, no tax (Shavell–Weiss):
  cost: agency C(V0) = 595.03, worker block 595.03, 7.6% below the benchmark's 644.31
  week   b/w      τ/w      job-finding
     1   0.6024  +0.0000   0.0564
    13   0.3620  +0.0000   0.0663
    26   0.2344  +0.0000   0.0730
    27   0.2275  +0.0000   0.0734
    52   0.1214  +0.0000   0.0806
    78   0.0742  +0.0000   0.0849
  worker block: V(week 1) = 16912.19 (agency 16912.19)
  max |p*_block − p_agency| = 8.12e-13, expected spell = 15.27 weeks, ΣΛ = 1.0000000000
```

Under the benchmark, job-finding rises as benefits run out, and from week 26 on it is the
autarky rate. Both optimal contracts lower benefits over the spell and raise the effort they ask
for. Without the tax the decline is steep: the replacement ratio falls from 0.60 to 0.12 within a
year, the shape of Ljungqvist and Sargent's Figure 22.2.1. With the tax the replacement ratio
starts near one and falls slowly. The incentive comes instead from a tax that rises with the
length of the spell, and a worker who finds a job in its first week gets a small subsidy. These
are the paper's two results, and the tax makes the contract far cheaper. In every contract the
block's effort matches the agency's to 1e-12, and its value for a newly unemployed worker equals
the promise. Both checks confirm that the contract is incentive compatible and that the block
solves the same worker problem. Mass is conserved at one.

The block's cost is the exact cost of the contract it is handed. Without the tax it equals the
agency's C(V0) to the cent. With the tax it exceeds C(V0) by 0.23. That gap comes from the clock:
from week 104 on, the handed contract is stationary at the value promised for that week, which
is incentive compatible but not optimal. On a 208-week clock the gap is gone.

Relative to the paper: the benchmark is a stand-in for the existing system the paper compares
with, not its calibration of it, so the savings are not the paper's figures. The spell clock stops
at 104 weeks. From there the contract turns stationary at the promised value, since a constant
contract on the absorbing week would leave no reason to search. The agency is solved on a grid in
promised utility with the first-order approach, and C is assumed convex, as the paper assumes. The
turnover is a device for giving the block a stationary population, and it is not in the paper.

## Run

```bash
julia --project=. examples/hopenhayn_nicolini/steady_state.jl
```

## References

- Hopenhayn and Nicolini (1997), "Optimal Unemployment Insurance," *JPE* 105(2), 412–438.
- Shavell and Weiss (1979), "The Optimal Payment of Unemployment Insurance Benefits over Time," *JPE*.
- Ljungqvist and Sargent (2012), *Recursive Macroeconomic Theory*, 3rd ed., ch. 22.
