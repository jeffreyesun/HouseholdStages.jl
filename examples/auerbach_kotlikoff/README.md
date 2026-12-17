# Auerbach and Kotlikoff (1987) — deterministic overlapping generations

## Mechanism

Each period a cohort of mass `1/N` is born with no wealth and lives exactly `N = 55` periods. It works
the first `N_work = 45` on a hump-shaped efficiency profile, paying a payroll tax `τ`, and then lives
on a pay-as-you-go pension that the tax balances. There is no income risk and no bequest, so the
household's one choice, how much to save each period, is a retirement saving decision. The
stationary cross-section of all cohorts supplies the economy's capital; the example's outer loop
finds the capital–labor ratio at which Cobb–Douglas prices and that supply agree, and solves it with
and without the pension to measure how much capital the pension crowds out.

## Chain

```
receipt ∘ savings ∘ aging ∘ birth
= WealthChangeStage ∘ ConsumptionSavingsStage ∘ AdvanceAgeStage ∘ EntryStage
```

on the layout `(wealth, age)`.

| Stage | Role |
|---|---|
| `WealthChangeStage` | cash on hand `(1+r)·a + y(age)`: after-tax wage times efficiency while working, the pension `b` after |
| `ConsumptionSavingsStage` | next-period assets `a'`, consumption `c = x − a'`, CRRA utility, discount `β` |
| `AdvanceAgeStage` | every cohort moves up one age; with `absorb_top = false` the oldest leave, so the last age has zero continuation value and consumes everything |
| `EntryStage` | a newborn cohort of mass `1/N` at zero wealth and age 1 |

The prices `(r, w)` and the pension `b = τ·w·L / (share retired)` reach the block through `env`. The
tâtonnement on `K/L` in `steady_state.jl` is the caller's.

## Results

```
  τ = 0.10: r = 0.0479, w = 1.0684, pension b = 0.4087
    K = 2.8608, L = 0.6955, K/Y = 2.579, ΣΛ = 1.000000
    assets by age: birth 0.000, peak 5.963 at age 42 (retirement after 45), last 0.744
    consumption: age 1 0.481, age 45 1.068, last 1.188
  τ = 0.00: r = 0.0287, w = 1.1579, pension b = 0.0000
    K = 3.6500, L = 0.6955, K/Y = 3.037, ΣΛ = 1.000000
    assets by age: birth 0.000, peak 8.328 at age 46 (retirement after 45), last 0.975
    consumption: age 1 0.544, age 45 0.993, last 0.968
  PAYG pension crowds out capital: K falls 21.6% (r rises 1.93 pp)
```

Mass is conserved at one. Assets trace the life-cycle hump: zero at birth, a peak at retirement,
and run down through retirement, the last of it consumed in the final age. The property checked is the A–K fiscal result: a 10% PAYG
pension lowers the steady-state capital stock by about a fifth and raises the interest rate by about
two percentage points, because households save less for a retirement the pension partly finances.
Labor is supplied inelastically, a simplification of A–K's consumption–leisure choice.

```
julia --project=. examples/auerbach_kotlikoff/steady_state.jl
```
