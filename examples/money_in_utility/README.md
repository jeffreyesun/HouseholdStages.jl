# Money-in-the-Utility (Sidrauski 1967 / Brock 1974)

Money is the single asset; the real value of end-of-period money balances
enters felicity directly.

## Household block (composition of existing stages only)

```
IncomeShock ∘ IncomeReceipt ∘ ConsumptionSavingsStage
=  MarkovStage(:income) ∘ IncomeStage ∘ ConsumptionSavingsStage
```

The block is byte-near the Aiyagari spine. The **only** Sidrauski change is
the savings utility closure:

```julia
savings = ContinuousArgmaxStage(layout; axis = :wealth,
    reward = (; before, after, env) -> begin
        c = before - after
        c > 0 || return typemin(Float64)
        u_crra(c, Val(σ)) + χ * u_crra(after / env.P, Val(σ_m))
    end) ∘ TimeDiscountingStage(layout; β)
```

`after` is the chosen next-period money holding `m'` (the saving on
the `:wealth` = money axis), and `m'/P` is real balances. That single additive
term is the whole MIU felicity modification — no new stage; the savings choice is
a `ContinuousArgmaxStage ∘ TimeDiscountingStage` whose pairwise reward names the
chosen holding directly.

## Solve

Partial equilibrium: `r`, `w`, `P` fixed and exogenous (`r < 1/β - 1` for
stationarity). One `solve_steady_state_given_env!`.

```
julia --startup-file=no --project=. examples/money_in_utility/steady_state.jl
```
