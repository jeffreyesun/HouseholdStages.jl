# Bachmann, Caballero and Engel (2013) — lumpy investment with maintenance

## Mechanism

A firm with profit `z·k^α` and persistent productivity adjusts its capital in lumps. Each period it
draws a fixed cost `ξ` from a uniform distribution on `[0, ξ_max]`, and adjusts when the value of
moving to its target, less `ξ` and the price of the investment, beats keeping its stock. Beside the
lumpy choice, it replaces a share `χ` of depreciation every period through maintenance investment,
which needs no fixed cost. A firm that does not adjust lets its capital decay only at `(1−χ)·δ`, so
it drifts away from target more slowly; the steady part of investment damps how much of investment
comes in lumps.

## Chain

```
shock ∘ cost_draw ∘ earn ∘ depreciate ∘ invest ∘ discount
= MarkovStage(:z) ∘ MarkovStage(:xi) ∘ UtilityStage ∘ WealthChangeStage(:k) ∘ ArgmaxStage(:k) ∘ TimeDiscountingStage
```

on the layout `(k, z, xi)`.

| Stage | Role |
|---|---|
| `MarkovStage` on `:z` | productivity shock, a Rouwenhorst AR(1) in logs |
| `MarkovStage` on `:xi` | the iid fixed cost, five points of a uniform distribution |
| `UtilityStage` | profit `z·k^α` less the maintenance investment `χ·δ·k` |
| `WealthChangeStage` | the decay maintenance does not replace, `k ↦ (1 − (1−χ)δ)·k`; the geometric grid has four nodes per `δ`, so this decay lands on a node both at the default `χ` and at `χ = 0` |
| `ArgmaxStage` | keep the stock for free, or move it, paying the investment and the fixed cost `ξ` |
| `TimeDiscountingStage` | the discount factor `β` |

## Results

`δ = 0.10`, and `χ = 0.487` solves `(1 − (1−χ)δ)² = 1 − δ`: two periods of decay with maintenance
equal one without. Both economies are then solved on one capital grid of 255 nodes from 0.25 to 201:

```
  ΣΛ = 1.000000
  capital grid [0.25, 201.2], 255 nodes, shared by both economies
  maintenance χ = 0.487  adjustment frequency 0.193, investment rate 0.100, maintenance share 0.487, mean k 13.46, mass in the 3 lowest and 3 highest k nodes 6.0e-19
  no maintenance         adjustment frequency 0.210, investment rate 0.100, maintenance share 0.000, mean k 13.46, mass in the 3 lowest and 3 highest k nodes 4.0e-11
  hazard by gap  log(target) − log(k)  (χ = 0.487 / χ = 0):
    [ -Inf, -0.20): 0.329 / 0.284
    [-0.20,  0.00): 0.001 / 0.000
    [ 0.00,  0.10): 0.000 / 0.000
    [ 0.10,  0.20): 0.000 / 0.000
    [ 0.20,  0.30): 0.046 / 0.031
    [ 0.30,  0.40): 0.160 / 0.141
    [ 0.40,   Inf): 0.495 / 0.466
```

A firm's target is the capital adjusters with its productivity choose, and its gap is the log of the
target less the log of its stock after decay. Mass is conserved at one, no mass reaches the ends of
the capital grid, and the aggregate investment rate equals `δ`, as a stationary capital stock
requires. Adjustment is lumpy: firms whose gap lies between −0.2 and 0.2 almost never adjust, the hazard
rises with the gap above 0.2, and firms more than 0.2 above their target adjust down at rate 0.33. With maintenance, 49% of investment needs no fixed cost and firms adjust
less often (19.3% a period against 21.0%) with the same mean capital, the damping of lumpiness BCE
stress. The hazard in each gap bin is no lower with maintenance, so the fall in frequency comes from
firms spending more time at small gaps, where the stock drifts from target more slowly.

Relative to the paper: the fixed cost takes five values, there are no aggregate shocks, and the
aggregate dynamics, where BCE measure the damping, are left to the caller.

```
julia --project=. examples/bachmann_caballero_engel/steady_state.jl
```
