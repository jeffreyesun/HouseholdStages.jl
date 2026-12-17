# Dynamic rational inattention — Steiner, Stewart and Matějka (2017)

Steiner, Stewart and Matějka (2017, *Econometrica*), "Rational Inattention Dynamics: Inertia and
Delay in Decision-Making".

## Mechanism

Each period the agent picks one of three actions. The payoff `u(a, ω) = 1{a = ω}` depends on a
persistent payoff state ω (it stays put with probability ρ = 0.8, otherwise moves to one of the
other two states) that the agent can learn about only at a Shannon cost λ per nat. The optimal
strategy is a dynamic logit, `P(a | ω, a₋) ∝ p(a | a₋)·exp((u(a, ω) + β·E V(ω′, a)) / λ)`, whose
default rule `p(a | a₋)` is the frequency with which the agent picks `a` after the previous action
`a₋`. The previous action is the origin of the action axis, and the default enters as the logit's
cost matrix `C[a, a₋] = −λ·log p(a | a₋)`, so that `exp(−C/λ)` is the default itself. Payoffs are
exogenous; the model closes when the default equals behaviour, which `steady_state.jl` reaches by a
damped iteration: solve at the current default, read the consecutive-action frequencies off the
stationary distribution, move the default toward them. The benchmark is static rational
inattention (Matějka and McKay), the same block with a default `q(a)` that ignores `a₋` and equals
the unconditional action share.

## Chain

```julia
draw     = MarkovStage(layout; axis = :omega, transition_matrix = state_transition(p))
remember = MarkovStage(layout; axis = :last,
                       transition_matrix = (; action) -> copy_to(action, p.n))
choice   = LogitChoiceStage(layout; axis = :action,
                            cost_matrix = FromEnv(:C), ε = FromEnv(:λ))
flow     = UtilityStage(layout; utility = (; omega, action) -> p.gain * (action == omega))
discount = TimeDiscountingStage(layout; β = p.β)

hh = draw ∘ remember ∘ choice ∘ flow ∘ discount
```

The layout is `(omega, last, action)`, three levels each.

| Stage | Role |
|---|---|
| `MarkovStage` (`:omega`) | The payoff state persists with probability ρ, else moves uniformly to another state. |
| `MarkovStage` (`:last`) | Copies the previous action onto `:last`, so the end-of-period distribution holds the state, the previous action and the current action together. |
| `LogitChoiceStage` (`:action`) | The attention-constrained choice: scale λ, origin = previous action, cost `−λ·log p(a \| a₋)` read from `env.C`. |
| `UtilityStage` | The payoff `1{a = ω}`. |
| `TimeDiscountingStage` | `V_start = β·V_end`, β = 0.9. |

Moments at the end of the block: the repeat share `P(a = a₋)`, the accuracy `P(a = ω)`, and the
shares from which the status-quo bias `P(a = a₋ | ω ≠ a₋)` is formed — the probability of keeping
the previous action after the payoff state has moved away from it, which is zero under full
information.

## Results

At λ = 0.5: ΣΛ = 1.00000000 after 42 iterations on the default; the repeat share is 0.8000 (the
moment and the sum over the stationary distribution agree); the consistent default puts
`p(a | a₋ = a) = 0.8000` on repeating against an unconditional action share of 0.3333; accuracy
`P(a = ω)` = 0.9176 and the status-quo bias is 0.2558.

| λ | SSM repeat | SSM `P(a=ω)` | SSM `P(rep \| moved)` | static repeat | static `P(a=ω)` | static `P(rep \| moved)` |
|---|---|---|---|---|---|---|
| 0.05 | 0.8000 | 1.0000 | 0.0000 | 0.8000 | 1.0000 | 0.0000 |
| 0.20 | 0.8000 | 0.9963 | 0.0145 | 0.7816 | 0.9867 | 0.0066 |
| 0.50 | 0.8000 | 0.9176 | 0.2558 | 0.5494 | 0.7870 | 0.1065 |
| 1.00 | 0.8000 | 0.7402 | 0.5443 | 0.3952 | 0.5761 | 0.2119 |
| 2.00 | 0.8000 | 0.5522 | 0.6977 | 0.3481 | 0.4519 | 0.2741 |

The property checked is inertia. The probability of repeating the previous action (0.80) is far
above its unconditional frequency (0.33), and the status-quo bias rises with the cost of attention,
from 0 at λ = 0.05 (near full information) to 0.70 at λ = 2. At every λ > 0.05 it is more than
twice the static benchmark's: with a default that remembers the last action, the agent spends its
attention on noticing when the state has moved and otherwise stays put, so it keeps the previous
action after a change far more often than a static rationally inattentive agent while matching the
state more often. In this symmetric parametrization the consistent dynamic default makes the
repeat share equal the state's own persistence ρ at every λ, so inattention shows in the timing of
switches rather than their frequency; the static agent's repeat share instead falls toward 1/3 as
its choices collapse onto the unconditional default.

A run takes about 35 seconds, most of it compilation:

```bash
julia --project=. examples/steiner_stewart_matejka/steady_state.jl
```
