# Campbell and Cocco (2015) — pay, prepay or default on a mortgage

## Mechanism

A homeowner holds liquid wealth and an amortising mortgage, and faces income risk and house-price
risk. Each period it chooses to pay (interest plus amortisation of 5% of the balance), to prepay (retire
the whole balance from liquid wealth) or to default (the balance is cleared, the home is lost, a
utility penalty `χ` is paid and the household rents at `ρ` per unit of house value from then on). An
outright owner pays no rent, so the home is worth the rent it saves; when house prices fall, rent
falls with them and a high balance is worth walking away from. Default is double-triggered: it needs
negative equity and a bad income draw. Households die at rate `δ` and are replaced by newborn owners
with a mortgage at 90% of the mean house value, so balances have a stationary cross-section. The
mortgage rate, the liquid return and the house-price process are exogenous.

## Chain

```julia
hh = shock_y ∘ shock_h ∘ receipt ∘ choose ∘ gate ∘ stigma ∘ pay ∘ setm ∘ sett ∘ forget ∘
     savings ∘ exit ∘ entry
```

| Stage | Exported stage | Role |
|---|---|---|
| shock_y | `MarkovStage` (`:income`) | Three-state income draw. |
| shock_h | `MarkovStage` (`:hp`) | House value: bust 2, normal 3, boom 4. |
| receipt | `IncomeStage` (`:wealth`) | Cash on hand `(1 + r_a)·a + y`. |
| choose | `ArgmaxStage` (`:action`) | Pay, prepay or default, onto an action axis grown from one level to three. |
| gate | `BorrowingConstraintStage` | Only an owner with a balance may prepay or default; paying or prepaying must leave positive consumption. |
| stigma | `UtilityStage` | The utility penalty `−χ` on default. |
| pay | `WealthChangeStage` (`:wealth`) | Liquid wealth falls by the action's outlay: `(r_m + amort)·m`, `(1 + r_m)·m`, or rent `ρ·hp` for a renter or a defaulter. |
| setm | `WealthChangeStage` (`:mortgage`) | The balance becomes `(1 − amort)·m` on paying, zero otherwise. |
| sett | `WealthChangeStage` (`:tenure`) | Default makes the household a renter. |
| forget | `ForgetfulSumStage` (`:action`) | Collapses the action axis. |
| savings | `ConsumptionSavingsStage` (`:wealth`) | Next liquid wealth; CRRA in consumption. |
| exit | `ExogenousExit` | Death at rate `δ = 0.03`. |
| entry | `EntryStage` | Newborn owners: zero liquid wealth, balance 2.7, ergodic income and house value. |

The action rides its own axis so that `pay` reads the chosen action beside the old balance. The
default and prepayment rates are moments of `stigma`, read on the action axis just after the choice.

## Results

`N_a = 50` liquid points on `[0, 30]`, 11 balances on `[0, 3]`; `β = 0.95`, `σ = 2`, `r_a = 0.02`,
`r_m = 0.05`, `ρ = 0.06`, `χ = 2`.

```
ΣΛ                        = 1.000000
mean liquid wealth        = 0.7115
mean mortgage balance     = 0.6821
owners                    = 0.8652
default rate              = 0.0108
prepayment rate           = 0.0370
default rate by hp [2.0, 3.0, 4.0] = [0.0304, 0.0074, 0.0000]
default rate, underwater  = 0.0700   (m > house value)
default rate, above water = 0.0041
underwater default by y [0.5, 1.0, 1.5] = [0.3283, 0.0000, 0.0000]
```

Default concentrates in the bust and among underwater loans (7.0% against 0.4% above water), and
among underwater loans it occurs only at the lowest income: the double trigger. Prepayment, by
households whose liquid wealth covers the balance, runs at 3.7% a year.

## Run

```bash
julia --project=. examples/campbell_cocco/steady_state.jl
```
