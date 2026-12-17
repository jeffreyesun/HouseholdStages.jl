# Samuelson (1969) — a constant risky share over a finite life

## Mechanism

An investor with no labor income lives 20 periods. Each period it chooses how much of its wealth to
consume and what share of the rest to hold in a risky asset whose excess return over the riskless
rate 1.02 is Gaussian with mean 0.04 and standard deviation 0.20; at the last age it consumes
everything. Under constant relative risk aversion the risky share is the same at every age and every
wealth level, while the share of wealth consumed rises with age to one. A cohort of newborns holding
wealth one enters each period and the oldest leave, so the cross-section holds mass `1/20` at each
age. Wealth lives on a geometric grid, which keeps the discretised problem homothetic; saving lands on
the same grid moved down one node, so even the poorest cell keeps positive consumption.

## Chain

```julia
hh = savings ∘ portfolio ∘ settle ∘ age ∘ entry
```

| Stage | Exported stage | Role |
|---|---|---|
| savings | `ConsumptionSavingsStage` (`:wealth`) | Consumption and saving onto the saving grid, CRRA, solved by the endogenous-grid method. |
| portfolio | `GaussianLoadingStage` (`:wealth`) | The risky share `θ ∈ [0, 1]`; next wealth `b'·(R_f + θ·(μ_x + σ_x·Z))`. |
| settle | `WealthChangeStage` (`:wealth`) | Next wealth from the saving grid back onto the state grid. |
| age | `AdvanceAgeStage` | Every cohort ages one period; the oldest leave. |
| entry | `EntryStage` | Newborns at age one with wealth one, mass `1/20`. |

The value function reaches its fixed point after one sweep per age. The portfolio stage carries the
mass and chosen share by saving node and age, and the saving by age; the savings stage carries cash on
hand by age, so the share consumed at each age is one less saving over cash on hand.

## Results

`N_w = 250` geometric points on `[10⁻⁵, 20]`, 20 ages; `β = 0.96`, `σ = 3`.

```
ΣΛ                               = 1.000000   (0.0500 per age)
risky share, ages 1–19, min / max = 0.3382 / 0.3385   (Merton μ/(σ·σ_x²) = 0.3333)
age   share (min–max across wealth)   c / cash (formula)   mean wealth
  1   0.3385 (0.3385–0.3385)          0.0655 (0.0662)      1.0244
  5   0.3385 (0.3385–0.3385)          0.0776 (0.0782)      0.8759
 10   0.3385 (0.3385–0.3385)          0.1052 (0.1058)      0.6553
 15   0.3385 (0.3384–0.3385)          0.1795 (0.1800)      0.3897
 18   0.3384 (0.3384–0.3385)          0.3434 (0.3438)      0.2054
 19   0.3384 (0.3382–0.3385)          0.5075 (0.5078)      0.1394
 20   0.0000 (0.0000–0.0000)          0.9999 (1.0000)      0.0710
```

The risky share is constant across ages and wealth to within 0.0003, as Samuelson shows; at the last
age nothing is saved, so no share is chosen. The share of cash on hand consumed rises from 0.066 to one
and stays within 0.001 of the discrete-time formula `k_a = 1/(1 + (β·E[R^(1−σ)]·k_{a+1}^(−σ))^(1/σ))`.

## Run

```bash
julia --project=. examples/samuelson/steady_state.jl
```
