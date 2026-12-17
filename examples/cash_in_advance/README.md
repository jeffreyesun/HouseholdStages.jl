# Cash-in-Advance (Clower 1967 / Lucas–Stokey 1987)

Money is the single asset; consumption is capped by the real value of the
money carried in: `c ≤ m / P`.

## Household block (composition of existing stages only)

```
IncomeShock ∘ IncomeReceipt ∘ ConsumptionSavingsStage
=  MarkovStage(:income) ∘ IncomeStage ∘ ConsumptionSavingsStage
```

The block is the Aiyagari spine. The Clower constraint is imposed **inside**
the savings reward by masking infeasible consumption:

```julia
reward = (; before, after, income, env) -> begin
    c = before - after
    c > 0 || return typemin(Float64)
    c > carried_in(before, income, env) / env.P ? -Inf : u_crra(c, Val(σ))
end
```

`before` is cash on hand after receipt (the savings-axis start coordinate),
`(1 + r)·m + w·y`, and `carried_in` recovers the money carried in,
`m = (before − w·y)/(1 + r)`; this period's income is spent next period. The
`-Inf` mask is the same mechanism the stage uses for `c ≤ 0`, and it lives
inside the argmax — so the cash constraint composes cleanly with **no new
stage and no second axis**. (A standalone constraint on *states* would break
the VFI metric; masking the *choice* does not.) Since `c ≤ m` leaves a
household at least its income, the money grid starts at `w·minimum(y_grid)`.

The `constrained` moment, on the savings choice, is the share whose saving is
the lowest grid node the constraint allows.

## Solve

Partial equilibrium: `r`, `w`, `P` fixed and exogenous (`r < 1/β - 1`). One
`solve_steady_state_given_env!`.

```
julia --startup-file=no --project=. examples/cash_in_advance/steady_state.jl
```
