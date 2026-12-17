# Arellano, Bai and Zhang (2012) — firm dynamics on defaultable debt

## Mechanism

An owner-managed firm with productivity `z` and capital `k` borrows in one-period bonds `a`
(`a < 0` is debt). Each period in good standing it chooses to repay or default; default discharges
the debt, the lenders seize the capital (the firm restarts at the smallest capital level) and the
firm is shut out of credit until it is readmitted with probability `ψ`. It then chooses next
capital `k'` and next bonds `a'`, paying out `c = x − k' − q(a', k', z)·a'` to an owner with CRRA
utility. Lenders price the debt by its default risk and by the share `ρ_rec` of the pledged,
depreciated capital they recover:

```
q(a', k', z) = (1/(1+rf)) · E[ (1 − D) + D · min(1, ρ_rec·(1−δ)k' / (−a')) | z ]
```

The schedule `q` is the caller's fixed point, solved in `steady_state.jl` by damped repricing; the
default policy `D` is the `default_choice` policy the default stage tabulates, the status each
good-standing cell chooses. The default rate is the mass that defaults over the good-standing mass
entering the default stage.
Financial development is the recovery share `ρ_rec`.

## Chain

```
shock ∘ default ∘ seize ∘ discharge ∘ receipt ∘ invest ∘ pay ∘ borrow ∘ readmit
```

| Step | Stage | Role |
|---|---|---|
| shock | `MarkovStage` on `:z` | Rouwenhorst productivity shock |
| default | `DefaultStage` on `:status` | repay or default; status 1 good, 2 excluded, 3 defaulted this period |
| seize | `MarkovStage` on `:k` | a firm that has just defaulted drops to the smallest capital |
| discharge | `WealthChangeStage` on `:wealth` | a defaulter's debt is set to zero |
| receipt | `WealthChangeStage` on `:wealth` | cash on hand `x = z·k^α + (1−δ)k + a` |
| invest | `ArgmaxStage` on `:k` | choice of next capital `k'` |
| pay | `WealthChangeStage` on `:wealth` | `x ← x − k'` |
| borrow | `ArgmaxStage` on `:wealth` ∘ `TimeDiscountingStage` | priced bond choice, reward `u(x − q(a',k',z)·a')`; an excluded firm holds `a' = 0` |
| readmit | `MarkovStage` on `:status` | readmission with probability `ψ`; a defaulter becomes excluded |

## Results

Two economies differing only in recovery, `ρ_rec = 0.3` and `0.7` (`β = 0.85`, `σ = 2`,
`rf = 0.04`, `α = 0.3`, `δ = 0.1`, `ψ = 0.5`; 5 productivity states, 7 capital levels, 90 wealth
nodes). Each `q` fixed point converges in under 20 iterations and ΣΛ = 1.

| | `ρ_rec = 0.3` | `ρ_rec = 0.7` |
|---|---|---|
| mean capital | 1.520 | 1.491 |
| mean debt | 0.385 | 0.404 |
| leverage (debt / k) | 0.253 | 0.271 |
| default rate (of firms in good standing) | 0.0158 | 0.0183 |
| excluded share | 0.030 | 0.035 |

Spreads at median productivity, in basis points:

| debt | `k' = 1`, low | `k' = 3`, low | `k' = 1`, high | `k' = 3`, high |
|---|---|---|---|---|
| 0.5 | 0 | 0 | 0 | 0 |
| 1.0 | 13755 | 1135 | 20 | 0 |
| 1.5 | 40188 | 8119 | 11280 | 0 |
| 2.0 | 56163 | 14124 | 18125 | 110 |

Properties checked: spreads rise with debt and fall with the capital pledged against it, and
better creditor recovery raises leverage, with more borrowing and more default.

```
julia --project=. examples/arellano_bai_zhang/steady_state.jl
```
