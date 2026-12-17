# Daruich (2022) — early childhood development policy

## Mechanism

A parent enters adulthood with wealth `b` and human capital `h`, earns `w·h` net of a labor tax
`τ`, invests `I` in its young child's skills, and then consumes and leaves a bequest. It cannot
borrow: investment is paid from cash on hand and wealth stays non-negative. A public
early-childhood program of size `g` reaches every child and raises the return to the parent's own
investment:

```
h' = A · h^ψ · (θ0 + I)^ρ · (1 + g)^κ · luck
```

The child is the next generation, so the dynastic value and the stationary distribution of
dynasties over `(b, h)` are one steady state at fixed `r` and `w`. The program is paid for by the
labor tax, which the caller sets by a damped fixed point so that `τ·w·E[h] = g`.

## Chain

```
earn ∘ choose ∘ pay ∘ grow ∘ forget ∘ luck ∘ bequeath
```

| Step | Stage | Role |
|---|---|---|
| earn | `IncomeStage` on `:wealth` | cash on hand `(1+r)b + (1−τ)·w·h` |
| choose | `ArgmaxStage` onto the auxiliary `:ie` axis | early investment; unaffordable levels ruled out |
| pay | `WealthChangeStage` on `:wealth` | pays `p_I·I` |
| grow | `WealthChangeStage` on `:h` | `h ← h'(I, h, g)` |
| forget | `ForgetfulSumStage` on `:ie` | collapses the auxiliary axis |
| luck | `MarkovStage` on `:h` | a one-node shock to the child's human capital |
| bequeath | `ConsumptionSavingsStage` with `β = α` | consumption and the bequest |

## Results

`σ = 1.5`, `α = 0.6`, `r = 0.5`, `A = 2`, `ψ = 0.3`, `ρ = 0.5`, `κ = 0.5`; 16 investment levels on
`[0, 1.5]`, 30 wealth and 20 human-capital nodes.

| | no program | program `g = 0.2` |
|---|---|---|
| ΣΛ | 1.000000 | 1.000000 |
| labor tax `τ` | 0 | 0.057 |
| mean private investment | 0.931 | 1.157 |
| mean human capital | 2.673 | 3.531 |
| mean bequest | 0.080 | 0.108 |
| intergenerational elasticity | 0.741 | 0.749 |

The intergenerational elasticity is the slope of `log E[h' | h]` on `log h`, weighted by the
stationary distribution of parents; the conditional means are the block's `at_start` moments on
`grow` (`Eh_child`, the expected post-luck child skill, over `h_mass`), paired with the measure
entering that stage.

Properties checked: the program, net of the tax that pays for it, raises mean human capital, and
parents invest more of their own. That crowding in follows directly from the technology: the
program multiplies the marginal product of private investment by `(1 + g)^κ`, so the run confirms
the assumed complementarity rather than testing for it. Persistence is essentially unchanged.

The program's long-run effect is several times its effect on one generation. Pushing the
no-program stationary parents once through the block solved with the program and its tax gives
the effect on their children; the new stationary distribution gives the effect once the gains
have compounded through parental human capital and bequests:

| mean child human capital | level | gain over no program |
|---|---|---|
| no program | 2.6726 | |
| one generation of no-program parents | 2.8385 | 0.1658 |
| program's stationary distribution | 3.5307 | 0.8580 |

The long-run gain is 5.17 times the one-generation gain.

## Relative to the paper

The paper's parents invest across several childhood stages, and the policy is "early" because
investment in an early stage raises the return to later investment. Here there is a single
childhood period, so "early" is only a label: the model has no distinction between early and late
investment and no dynamic complementarity across child stages. The program enters skill
production as a multiplicative input, luck is a one-node shock to the child's human capital, the
parent cannot borrow, and `r` and `w` are fixed, with the caller balancing the tax.

```
julia --project=. examples/daruich/steady_state.jl
```
