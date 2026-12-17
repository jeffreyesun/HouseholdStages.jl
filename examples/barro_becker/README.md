# Barro and Becker (1989) — fertility choice in a dynasty

## Mechanism

An adult inherits wealth `b`, earns `w`, and chooses how many children `n` to have and how much to
leave each of them. Each child costs `θ` goods to raise, and altruism toward each child falls with
their number:

```
V(b) = max_{n, b'}  u(c) + α·n^(1−ε)·V(b'),     c = (1+r)b + w − θn − n·b'
```

with `u(c) = c^(1−σ)/(1−σ)` and `σ < 1`, so that utility is positive and a child adds to the
dynasty's welfare. A generation is one period; the children are the next generation, so the
dynastic value and the distribution of dynasties are one stationary problem. Births scale the
population; the mean number of children `n̄` reaches the block through `env.nbar`, which divides
the births so the measure stays a distribution. The caller finds `n̄` by iterating generations at
the solved policy with `forward!`, renormalising each time, then solves the block at that `n̄`.

## Chain

```
earn ∘ choose_n ∘ rear ∘ bequeath ∘ weigh ∘ split ∘ forget
```

| Step | Stage | Role |
|---|---|---|
| earn | `WealthChangeStage` on `:wealth` | cash on hand `(1+r)b + w` |
| choose_n | `ArgmaxStage` onto the auxiliary `:n` axis | number of children; unaffordable family sizes ruled out |
| rear | `WealthChangeStage` on `:wealth` | pays `θ·n` |
| bequeath | `ConsumptionSavingsStage` with `β = α` | consumption and the total bequest `n·b'` |
| weigh | `PointwiseScaleStage` | continuation times `n^(1−ε)`, mass times `n / n̄` |
| split | `WealthChangeStage` on `:wealth` | each child inherits `b' = (n·b') / n` |
| forget | `ForgetfulSumStage` on `:n` | collapses the auxiliary axis |

## Results

`σ = 0.3`, `α = 0.4`, `ε = 0.2`, `θ = 0.5`, `w = 1`; 41 fertility levels on `[0.5, 2.5]`, 80
wealth nodes.

| | `r = 1.75` | `r = 1.90` |
|---|---|---|
| ΣΛ | 1.000000 | 1.000000 |
| population growth `n̄` | 1.606 | 2.092 |
| Euler fertility `(α(1+r))^(1/ε)` | 1.611 | 2.100 |
| mean inherited wealth | 2.102 | 3.875 |

Properties checked: fertility matches the dynasty's Euler equation `α(1+r)n^(−ε) = 1` within a
grid step, and a higher return on wealth raises fertility, the Barro–Becker link between interest
rates and population growth. At `r = 1.75` the steady-state bequest implied by the first-order
conditions is 2.13, beside the 2.10 the run gives.

```
julia --project=. examples/barro_becker/steady_state.jl
```
