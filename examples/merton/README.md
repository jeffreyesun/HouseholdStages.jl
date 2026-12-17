# Merton (1969) — consumption and a risky share without labor income

## Mechanism

An investor with no labor income chooses how much of its wealth to consume, and what share of the
rest to hold in a risky asset whose excess return over the riskless rate 1.02 is Gaussian with mean
0.04 and standard deviation 0.20. Under constant relative risk aversion the problem is homothetic: the
risky share is the same at every wealth level, close to the Merton share `μ/(σ·σ_x²)`, and
consumption is a constant fraction of wealth. Investors die at rate `δ` and are replaced by newborns
holding wealth one, which gives wealth a stationary cross-section; survivors hold actuarially fair
annuities, so returns are grossed up by `1/(1 − δ)` and the problem is Merton's in discrete time with
discount factor `β·(1 − δ)^σ`. The wealth grid is geometric, which keeps the discretised problem
homothetic.

## Chain

```julia
hh = savings ∘ portfolio ∘ exit ∘ entry
```

| Stage | Exported stage | Role |
|---|---|---|
| savings | `ConsumptionSavingsStage` (`:wealth`) | Consumption and saving, CRRA, solved by the endogenous-grid method. |
| portfolio | `GaussianLoadingStage` (`:wealth`) | The risky share `θ ∈ [0, 1]`; next wealth `b'·(R_f + θ·(μ_x + σ_x·Z))/(1 − δ)`. |
| exit | `ExogenousExit` | Death at rate `δ = 0.05`. |
| entry | `EntryStage` | Newborns at wealth one. |

The savings stage carries mass, wealth and consumption by wealth node, and the portfolio stage the
mass and chosen share by wealth node, so the profiles are read from moments.

## Results

`N_w = 150` geometric points on `[0.02, 50]`; `β = 0.97`, `σ = 3`, `δ = 0.05`. Profiles are read on the
occupied nodes in `[0.1, 12.5]`.

```
ΣΛ                        = 1.000000
mean wealth               = 1.1139
wealth nodes checked      = 92, on [0.10, 12.11]
risky share  min / max    = 0.3380 / 0.3385
Merton share μ/(σ·σ_x²)   = 0.3333
c / wealth   min / max    = 0.0750 / 0.0750
c / wealth at that share  = 0.0760   (discrete-time formula)
```

The risky share is constant across a hundredfold range of wealth and within 0.005 of the
continuous-time Merton share; the consumption–wealth ratio is constant and within 0.001 of the
discrete-time formula `1 − (β(1 − δ)^σ·E[R^(1−σ)])^(1/σ)`.

## Run

```bash
julia --project=. examples/merton/steady_state.jl
```
