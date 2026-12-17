# de la Croix and Doepke (2003) — inequality and growth through differential fertility

## Mechanism

An adult with human capital `h` earns `w·h` over the time not spent raising children. It chooses
the number of children `n`, each taking a share `φ` of its time, and the schooling `e` of each
child, bought at the teacher wage `w·h̄`. It values its children through a warm glow over their
number and human capital:

```
max_{n, e}  ln c + γ·ln(n·h'),     c = w·h·(1 − φn) − n·e·w·h̄,     h' = B·(θ + e)^η · h^τ
```

The time cost of a child rises with the parent's wage while schooling is priced at the average
wage, so poorer parents have more children and school them less; below a threshold they do not
school them at all, and have `γ / ((1+γ)φ)` children. Each child's human capital also takes a
one-node luck shock. Births scale the population; the mean number of children `n̄` reaches the
block through `env.nbar`. The caller iterates generations at the solved policy with `forward!`
to find `n̄` and the stationary distribution of human capital, then solves the block at that
`n̄`. The teacher wage is held at `h̄ = 1` (partial equilibrium).

## Chain

```
choose_n ∘ choose_e ∘ enjoy ∘ breed ∘ grow ∘ forget_n ∘ forget_e ∘ luck
```

| Step | Stage | Role |
|---|---|---|
| choose_n | `ArgmaxStage` onto the auxiliary `:n` axis | number of children |
| choose_e | `ArgmaxStage` onto the auxiliary `:e` axis | schooling per child |
| enjoy | `UtilityStage` | `ln c + γ·ln(n·h')`, `−∞` where consumption is not positive |
| breed | `PointwiseScaleStage` | passes no continuation back; mass times `n / n̄` |
| grow | `WealthChangeStage` on `:h` | `h ← B·(θ + e)^η·h^τ` |
| forget_n, forget_e | `ForgetfulSumStage` | collapse the two auxiliary axes |
| luck | `MarkovStage` on `:h` | a one-node shock to the child's human capital |

## Results

`γ = 0.3`, `φ = 0.1`, `θ = 0.05`, `η = 0.5`, `τ = 0.3`, `B = 4.5`; 26 fertility levels on
`[0.5, 3]`, 31 schooling levels on `[0, 0.75]`, 25 human-capital nodes.

| | |
|---|---|
| ΣΛ | 1.000000 |
| population growth `n̄` | 2.102 |
| mean schooling per child | 0.016 |
| mean human capital | 1.193 |
| cov(n, h) across parents | −0.112 |

| `h` | `n(h)` | `e(h)` |
|---|---|---|
| 0.20 | 2.30 | 0.000 |
| 0.80 | 2.30 | 0.000 |
| 1.27 | 1.90 | 0.025 |
| 2.01 | 1.50 | 0.100 |
| 3.18 | 1.40 | 0.200 |
| 5.05 | 1.30 | 0.400 |
| 8.00 | 1.20 | 0.725 |

Properties checked: fertility falls and schooling rises with parental human capital, and parents
who do not school their children have 2.30 children, the closed form `γ / ((1+γ)φ) = 2.31` on the
grid.

```
julia --project=. examples/de_la_croix_doepke/steady_state.jl
```
