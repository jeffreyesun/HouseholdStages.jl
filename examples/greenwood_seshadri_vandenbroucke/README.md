# Greenwood, Seshadri and Vandenbroucke (2005) — the baby boom and the baby bust

## Mechanism

An adult of productivity `z` earns `w·z` over the time not spent raising children and has a
non-labor income `y0`. It chooses the number of children `n`, each taking a share `τ` of its
time:

```
max_n  ln c + ψ·ln n,     c = w·z·(1 − τn) + y0,     n = ψ/(1+ψ) · (1 + y0/(w·z)) / τ
```

Rising wages raise the opportunity cost of a child against the non-labor income, so fertility
falls along the wage trend and is lower for the more productive. Household technology that cuts
the time cost `τ` raises fertility in proportion to `1/τ`. A generation is one period and
children inherit productivity by a Markov chain. The 1900 steady state is a balanced-growth path whose growth rate `n̄` reaches the block through
`env.nbar`, found by iterating generations with `forward!`; the century is the caller's path of
wages and time costs, run with `solve_transition_given_env_path!` without renormalising, so the
population grows. Births are counted per adult: each adult is the sole parent of its children,
so `n` is the generation's growth factor, and a couple's count is twice it.

Relative to the paper: there is no child quality, no saving and no household production sector.
The household technology enters only as the caller's path for the time cost of a child, a single
step from 0.25 to 0.15 at the 1960 generation standing in for the diffusion of household
appliances, so the baby boom is an input to the run rather than an outcome of it.

## Chain

```
choose_n ∘ enjoy ∘ breed ∘ forget ∘ inherit
```

| Step | Stage | Role |
|---|---|---|
| choose_n | `ArgmaxStage` onto the auxiliary `:n` axis | number of children |
| enjoy | `UtilityStage` | `ln c + ψ·ln n` at the period's `w` and `τ` |
| breed | `PointwiseScaleStage` | passes no continuation back; mass times `n / n̄` |
| forget | `ForgetfulSumStage` on `:n` | collapses the auxiliary axis |
| inherit | `MarkovStage` on `:z` | children keep the parent's productivity with probability `ρ_z` |

## Results

`ψ = 0.125`, `y0 = 3`, `z ∈ {0.5, 1, 2}`, `ρ_z = 0.6`; 41 fertility levels on `[0.25, 4.25]`.
Generations are 20 years; wages grow 35% a generation and the time cost falls from 0.25 to 0.15
between the 1940 and 1960 generations.

1900 steady state: ΣΛ = 1.000000, growth factor `n̄` = 2.4525 children per adult per generation
(4.905 per couple). Fertility by productivity on the grid against the closed form: 3.15
against 3.111 at `z = 0.5`, 1.75 against 1.778 at `z = 1`, 1.15 against 1.111 at `z = 2`; the
largest gap, 0.039, is below the grid step of 0.10.

| Generation | wage | time cost | children per adult | population |
|---|---|---|---|---|
| 1900 | 1.00 | 0.25 | 2.453 | 1.000 |
| 1920 | 1.35 | 0.25 | 1.939 | 2.453 |
| 1940 | 1.82 | 0.25 | 1.553 | 4.754 |
| 1960 | 2.46 | 0.15 | 2.062 | 7.383 |
| 1980 | 3.32 | 0.15 | 1.703 | 15.223 |
| 2000 | 4.48 | 0.15 | 1.454 | 25.917 |
| 2020 | 6.05 | 0.15 | 1.263 | 37.696 |

Property checked: fertility falls with productivity and matches the closed form to within the
grid. Along the century, children per adult fall with every wage rise at an unchanged time cost
(1900 to 1940 and 1960 to 2020). The rise from 1.553 to 2.062 in the 1960 generation is the cut in
the time cost passed through the first-order condition, so it holds by construction and is not a
test of the model.

```
julia --project=. examples/greenwood_seshadri_vandenbroucke/steady_state.jl
```
