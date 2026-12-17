# Conesa–Krueger (1999) — OLG with PAYG social security

A finite-horizon OLG household à la **Conesa & Krueger (1999)**, "Social
Security Reform with Heterogeneous Agents": an `N`-period household that saves
against a hump-shaped earnings profile and persistent income risk, embedded in
an unfunded pay-as-you-go (PAYG) social security system. Working-age agents pay
a flat payroll tax `τ` on labor earnings; retirees draw a flat benefit `b`. The
household block is a `∘`-composition of existing stages with age carried as a
full state axis — **no bespoke household stage** — with the social-security
wedge riding the receipt closure.

## Household block

```
IncomeShock ∘ Receipt+SS ∘ ConsumptionSavings ∘ AdvanceAgeStage ∘ EntryStage
```

| stage | library stage | does |
|---|---|---|
| `IncomeShock` | `MarkovStage` | persistent earnings risk on the `:income` axis |
| `Receipt+SS` | `WealthChangeStage` | `b ↦ (1+r)·b + (1−τ)·y(age)·ε + benefit(age)` |
| `ConsumptionSavings` | `ConsumptionSavingsStage` | pick next wealth `b'`, `c = x − b'`, CRRA |
| `AdvanceAgeStage` | `AdvanceAgeStage` | age every household one level; the oldest cohort leaves the population |
| `EntryStage` | `EntryStage` | inject the newborn cohort at age 1 |

The social-security tax/benefit is **not a new stage** — it is the receipt
`WealthChangeStage` closure reading the agent's age. A worker (`age ≤
retire_age`) pays the payroll tax and earns the hump wage; a retiree has zero
labor earnings and draws the flat benefit.

## The finite-horizon OLG solve

`AdvanceAgeStage` ages every household and drops the oldest cohort;
`EntryStage` injects the next newborn cohort (zero wealth, ergodic income, unit
mass) at age 1. The block's stationary distribution is therefore the life-cycle
cross-section: one unit cohort at every age. `solve_steady_state_given_env!`
solves `V` and `Λ` together — `V` is the finite-horizon backward induction
(death of the oldest cohort ends the recursion; no bequest) and `Λ` is each
age's cohort distribution — so the ordinary stationary solve is the OLG
steady state, with no driver-side age sweep.

## The PAYG balance loop

On top of the household block the unfunded benefit `b` is pinned by

```
b · (#retired cohorts) = τ · (aggregate labor earnings).
```

Because `b` enters retirees' receipt, this is a fixed point: re-solve the block,
update `b = τ·E / R`, iterate to convergence. (Labor supply is inelastic and
earnings are exogenous, so `E` is independent of `b` and the loop converges
essentially one-shot — but it is a genuine balance condition, run as written.)
Pass `balance = false` to fix `b` at `b0` for pure partial equilibrium.

## Equilibrium

Prices `r` and the earnings profile `y(age)` are **exogenous** (partial
equilibrium); the **PAYG social-security system clears** (benefits = taxes).

## Run

```julia
julia --project=. examples/conesa_krueger/steady_state.jl
```

With the default calibration (`N = 24`, retire at 16, `τ = 0.10`) the benefit
balances at a replacement rate `b/peak-wage ≈ 0.18`, total benefits paid equal
total payroll taxes, per-age cohort mass is conserved at 1.0, and the wealth
profile is the textbook OLG hump: zero at birth, accumulation through working
life, a peak just after retirement, and decumulation thereafter.
