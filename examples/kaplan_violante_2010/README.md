# Kaplan and Violante (2010) — how much consumption insurance beyond self-insurance?

## Mechanism

Households live from 25 to 84, work until 59 and then draw a pension proportional to their last
permanent income. Log earnings are a hump-shaped age profile plus a random-walk permanent component
`z` and an iid transitory component `ε`; the household's one choice is how much to save, with no
borrowing. A finite life keeps the random walk on a bounded grid. The permanent increment `η` is its
own iid axis, drawn and then added to `z`, so this period's `η` and `ε` are independent of everything
a household brings into the period, and the insurance coefficient `φ_x = 1 − cov(Δlog c, x)/var(x)`
of each shock reads directly off the stationary cross-section: with three symmetric points it is one
minus the gap in mean log consumption between the high and low draw over twice the shock's size.

## Chain

```
draw_η ∘ add_η ∘ draw_ε ∘ receipt ∘ savings ∘ aging ∘ birth
= MarkovStage(:eta) ∘ MarkovStage(:perm) ∘ MarkovStage(:transitory) ∘ WealthChangeStage ∘ ConsumptionSavingsStage ∘ AdvanceAgeStage ∘ EntryStage
```

on the layout `(wealth, perm, eta, transitory, age)`.

| Stage | Role |
|---|---|
| `MarkovStage` on `:eta` | the iid permanent increment: one `z` step down, none, or up, with the up and down probabilities set so the walk has variance `σ²_η` a year |
| `MarkovStage` on `:perm` | a shift matrix per (eta, age): `z` moves with `η` while working, held at the grid's edges, and is frozen in retirement |
| `MarkovStage` on `:transitory` | the iid transitory shock, variance `σ²_ε` |
| `WealthChangeStage` | cash on hand `(1+r)·a + κ(age)·exp(z + ε)` while working, `repl·κ(59)·exp(z)` after |
| `ConsumptionSavingsStage` | next-period assets on a grid from zero, CRRA utility |
| `AdvanceAgeStage` | every cohort moves up one age; the oldest leave |
| `EntryStage` | 25-year-olds with no wealth and `z` drawn from a normal of variance `σ²_z0` |

## Results

```
  ΣΛ = 1.000000, mean wealth = 6.146
  assets by age: 25 = 0.000, 45 = 4.293, peak 14.577 at 60 (retire after 59), 84 = 0.742
  insurance of transitory shocks φ_ε = 0.861
  insurance of permanent shocks  φ_η = 0.115 (ages 25–34: 0.039, ages 50–59: 0.264)
```

Mass is conserved at one, and assets peak at retirement. The property checked is KV's: households
insure most of a transitory shock by saving (`φ_ε ≈ 0.86`; KV report 0.82 under a zero borrowing
limit) and little of a permanent one (`φ_η ≈ 0.12`, against KV's 0.07–0.23), and insurance of
permanent shocks rises with age as wealth accumulates.

Relative to the paper: there is no mortality risk before 84, the pension is a flat replacement of
last-age earnings rather than the US benefit formula, the borrowing limit is zero rather than the
natural limit, and the shocks are three-point rather than normal.

```
julia --project=. examples/kaplan_violante_2010/steady_state.jl
```
