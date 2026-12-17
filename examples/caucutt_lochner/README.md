# Caucutt and Lochner (2020) — early and late childhood investment under credit constraints

## Mechanism

A parent lives through two periods of its child's childhood. Entering early childhood with wealth
`b` and human capital `h`, it earns `w·h`, invests `I_e` in the young child, and saves; in late
childhood it earns again, invests `I_l`, consumes, and leaves a bequest. It cannot borrow in
either period: each investment is paid from cash on hand and wealth stays non-negative. The
child's human capital is a CES aggregate of the two investments,

```
h' = A · h^ψ · (γ·I_e^φ + (1−γ)·I_l^φ)^(ρ/φ) · luck
```

and with `φ < ρ` the investments are dynamic complements: early investment raises the return to
late investment. The child is the next generation, so the dynastic value and the stationary
distribution of dynasties over `(b, h)` are one steady state, solved at fixed `r` and `w`.

## Chain

```
earn_early ∘ choose_early ∘ pay_early ∘ save_early ∘ earn_late ∘ choose_late ∘ pay_late
           ∘ grow_child ∘ forget_early ∘ forget_late ∘ luck ∘ bequeath
```

| Step | Stage | Role |
|---|---|---|
| earn_early, earn_late | `IncomeStage` on `:wealth` | cash on hand `(1+r)b + w·h` |
| choose_early | `ArgmaxStage` onto the auxiliary `:ie` axis | early investment; unaffordable levels ruled out |
| pay_early | `WealthChangeStage` on `:wealth` | pays `p_e·I_e` |
| save_early | `ConsumptionSavingsStage` with `β` | consumption and saving between the two periods, no borrowing |
| choose_late | `ArgmaxStage` onto the auxiliary `:il` axis | late investment; unaffordable levels ruled out |
| pay_late | `WealthChangeStage` on `:wealth` | pays `p_l·I_l` |
| grow_child | `WealthChangeStage` on `:h` | `h ← h'(I_e, I_l, h)` |
| forget_early, forget_late | `ForgetfulSumStage` | collapse the two auxiliary axes |
| luck | `MarkovStage` on `:h` | a one-node shock to the child's human capital |
| bequeath | `ConsumptionSavingsStage` with `β = α` | consumption and the bequest |

## Results

`σ = 1.5`, `β = 0.6`, `α = 0.6`, `r = 0.6`, `A = 3`, `ψ = 0.2`, `ρ = 0.5`, `γ = 0.5`; 15 investment
levels on `[0.02, 3]`, 30 wealth and 16 human-capital nodes.

| | complements `φ = −0.5` | with early subsidy `p_e = 0.75` | substitutes `φ = 0.9` | with early subsidy |
|---|---|---|---|---|
| ΣΛ | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| mean early investment | 0.448 | 0.682 | 0.020 | 0.234 |
| mean late investment | 0.641 | 0.835 | 1.781 | 1.499 |
| corr(early, late) | 0.811 | 0.871 | — | 0.222 |
| share at the top investment level | 0.000 | 0.000 | 0.000 | 0.000 |
| mean human capital | 2.680 | 3.323 | 3.571 | 3.565 |
| mean bequest | 0.247 | 0.259 | 0.276 | 0.284 |

Property checked: subsidising early investment raises late investment when the two are dynamic
complements (0.641 to 0.835) and lowers it when they are substitutes (1.781 to 1.499); with
complements the subsidy raises mean human capital. No household reaches the top investment level.
With substitutes and no subsidy every parent invests the grid's least amount early, 0.02, and puts
everything into late investment, so the correlation of the two is undefined there.

Relative to the paper: goods investment only (no time input), a discrete investment grid, a
one-node luck shock on the child's skill, no borrowing at all rather than limited borrowing, and
fixed `r` and `w`.

```
julia --project=. examples/caucutt_lochner/steady_state.jl
```
