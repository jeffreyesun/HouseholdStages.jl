# Mazzocco (2007), "Household Intertemporal Behaviour: A Collective Characterization and a Test of Commitment"

Only the decision side ships: Section 2.3's household, which lives T periods, so there is no steady
state, and no Jacobians are claimed.

## Mechanism

Two members share private goods c1, c2 and a public good Q at price P, save in one safe asset at
return R, and each draws its own income. They commit within a period but not to future plans: from
the second period on, each member's value must reach its reservation utility ū_i,t(a, ω), which
Assumption 4 asks to increase in savings. In Marcet–Marimon form the state carries member 1's
relative Pareto weight M, and each period the weight moves to the nearest one at which both members
are willing to stay. Both members have the same β, beliefs and CRRA curvature γ, with
u_i(c, Q) = u(c) + ψ·u(Q), so the intratemporal split has a closed form, and debt is limited to b,
with s_T ≥ 0 in the last period.

**The reservation utilities are the builder's, not the paper's**, which leaves them general within
Assumption 4: here ū_i,t(a, ω) is member i's value of living alone from period t, on its own income
and the share κ of the household's wealth. The driver checks that it rises in wealth.

## Chain

```julia
move ∘ period          # period = receipt ∘ savings ∘ draw; each member's value by member_block
```

| Stage | Role |
|---|---|
| `DeterministicContinuousStage(:M)` | The weight moved to the nearest one at which both members' values reach ū, read from `env`. |
| `IncomeStage` | Cash on hand R·a + y1(ω) + y2(ω). |
| `ConsumptionSavingsStage` | The planner's saving, its reward D(M)^γ·u(c), the value of M·u1 + u2 at the best split of c. |
| `MarkovStage(:income)` | Each member's income, two states, independent. |

`member_block` follows the planner's policy for one member: `IncomeStage`, `UtilityStage` (its
flow utility at the policy), `DeterministicContinuousStage(:wealth)` (to the saving chosen),
`TimeDiscountingStage` and the income draw. `single_block` is the planner's period without a
partner, and gives ū.

It is a semi-example in that the driver runs the periods back by hand. In each period it runs the
planner's `backward!` from M·V1′ + V2′, runs each member's value through the seated policy, finds the
weights at which member 1's value, increasing in M, and member 2's, decreasing, meet ū by
interpolating between nodes, and seats the move. Then it pushes a cohort through `forward!`.

## Results

`steady_state.jl` runs in about 15 seconds.

```
Mazzocco limited commitment: T = 10, β = 0.97, R = 1.03, γ = 2.0, ψ = 0.15, P = 1.0, incomes 0.6/1.4, ρ = 0.90, κ = 0.50, b = 1.0
45 wealth × 4 income × 25 weight nodes, M on [0.10, 10.00]
reservation utilities: never binding
  cells whose weight moved 0; (a, ω) no weight serves 0, the cohort's mass there at most 0.00e+00
  where served: smallest V − ū Inf; largest |V − ū| of the member who moved the weight 0.00e+00, within 1e-10: true
  mean log M in period T by income (y1, y2) lo/lo, lo/hi, hi/lo, hi/hi: +0.0000, +0.0000, +0.0000, +0.0000
  t   mass                mean wealth   share off M0   at −b
  1   1.000000000000000     0.0000        0.0000       0.0000
  ...
  7   1.000000000000000     0.5445        0.0000       0.0325
  ...
  10  1.000000000000000     0.2557        0.0000       0.0000
  end 1.000000000000000
reservation utilities: alone with κ of the wealth (smallest rise in wealth 1.489e-02)
  cells whose weight moved 22964; (a, ω) no weight serves 9, the cohort's mass there at most 2.65e-06
  where served: smallest V − ū 0.000e+00; largest |V − ū| of the member who moved the weight 0.00e+00, within 1e-10: true
  mean log M in period T by income (y1, y2) lo/lo, lo/hi, hi/lo, hi/hi: +0.0000, -0.7379, +0.7379, +0.0000
  t   mass                mean wealth   share off M0   at −b
  1   1.000000000000000     0.0000        0.0000       0.0000
  ...
  5   1.000000000000000     0.5207        0.0103       0.0280
  6   1.000000000000000     0.5817        0.1182       0.0309
  7   1.000000000000000     0.6006        0.3698       0.0275
  ...
  10  1.000000000000000     0.3030        0.7149       0.0000
  end 1.000000000000000
```

With reservation utilities that never bind, the weight stays at M0 and the block is the
full-commitment household. With the builder's ū, a moved weight gives its member exactly ū, and no
member's value is below its ū wherever a weight serves both. The weight moves toward the member
whose income is high, by the same amount either way. The cohort holds more wealth than under full
commitment in every period after the first. At 9 (a, ω) no weight in [0.1, 10] serves both members:
4 at a debt of 0.75 or more with one income high in the last period, where the weight that would
serve both lies outside that range; 5 at the top two wealth nodes, where the household's cash lies
beyond the grid and is cut off. The cohort's mass there is at most 2.65e−6, and mass is conserved
through every period.

Relative to the paper:

- The members share β, beliefs and γ; the paper allows each its own.
- Debt is limited to b in every period but the last; the paper asks only s_T ≥ 0.
- The Euler-equation tests, Theorem 2 among them, and the data are not built.

## Run

```bash
julia --project=. examples/mazzocco/steady_state.jl
```

## References

- Mazzocco (2007), "Household Intertemporal Behaviour: A Collective Characterization and a Test of
  Commitment," *Review of Economic Studies* 74(3). Section 2.3, program (6), the
  Marcet–Marimon form of Section 3, and Assumption 4; read in the 2002 working paper, "Household
  Intertemporal Behavior: a Collective Characterization and Empirical Tests."
