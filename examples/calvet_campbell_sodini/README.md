# Calvet, Campbell and Sodini (2009) — partial rebalancing of the risky share

## Mechanism

A household saves in a riskless asset (gross return 1.02) and a risky one (0.85 or 1.25, iid), and
carries its risky share as a state. A return moves wealth and, passively, the share: after a good
return the risky asset is a larger part of the portfolio. Each period the household picks a target
share and the probability `θ` with which it moves to the target this period, at a convex cost
`κ·(1 + w)^(1−σ)·θ²/2` that scales with wealth as the value function does; with probability `1 − θ`
it holds the drifted share. It then chooses consumption and saving, and the share applies to what it
saves. Rebalancing is partial on average, and the share a household enters the period with moves
with the return just realised.

## Chain

```julia
hh = shock_R ∘ shock_y ∘ returns ∘ drift ∘ choose ∘ rebal ∘ forget ∘ savings
```

| Stage | Exported stage | Role |
|---|---|---|
| shock_R | `MarkovStage` (`:ret`) | iid risky return. |
| shock_y | `MarkovStage` (`:income`) | Two-state income draw. |
| returns | `WealthChangeStage` (`:wealth`) | `w ↦ w·(R_f + s·(R − R_f)) + y`. |
| drift | `WealthChangeStage` (`:share`) | The passive share `s ↦ s·R/(R_f + s·(R − R_f))`. |
| choose | `ArgmaxStage` (`:target`) | The target share, onto a target axis grown from one level to eleven; ties go to the share held. |
| rebal | `MixingStage` (`:share`) | Probability `θ` of moving to the target (`K_A`) against holding (`K_B`), at the convex cost. |
| forget | `ForgetfulSumStage` (`:target`) | Collapses the target axis. |
| savings | `ConsumptionSavingsStage` (`:wealth`) | Next wealth; CRRA in consumption. |

The target rides its own axis so that `rebal` can move the share to it. The rebalancing moments are
moments of `rebal`, read on what enters it and weighted by wealth: the share of the gap
`|target − share|` closed in a period is `∫ w·θ*·gap / ∫ w·gap`.

## Results

`N_w = 50` log-spaced points on `[0, 40]`, 11 shares on `[0, 1]`; `β = 0.97`, `σ = 5`, `κ = 1500`.

```
ΣΛ                          = 1.000000
mean wealth                 = 15.6118
mean rebalancing prob. θ*   = 0.2854
share of the gap closed     = 0.5304
mean / sd of the risky share = 0.3676 / 0.1682
drifted share, low / high R = 0.3334 / 0.4211
target share,  low / high R = 0.3901 / 0.3679
```

Households close about half the gap to their target each period, the adjustment speed Calvet,
Campbell and Sodini estimate. The share held after a high return exceeds the share after a low one
by nine points while the targets barely differ: shares drift with realised returns.

## Run

```bash
julia --project=. examples/calvet_campbell_sodini/steady_state.jl
```
