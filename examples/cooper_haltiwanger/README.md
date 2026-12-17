# Cooper and Haltiwanger (2006) — the nature of capital adjustment costs

## Mechanism

A plant with profit `z·k^θ` and persistent productivity `z` chooses next year's capital each year.
Three frictions act at once: a convex cost `γ/2·(i/k)²·k` that penalises large adjustments, fixed
costs paid whenever the plant invests or disinvests — `F·k` of capital and the share `1−λ` of the
year's profit — and a resale price `p_s < 1` on capital sold, which makes disinvestment partly
irreversible. Keeping the depreciated stock is the one free move. The plant therefore sits still when its capital is close to
target, adjusts in a lump when it drifts far enough, and disinvests less readily than it invests.

## Chain

```
shock ∘ earn ∘ depreciate ∘ invest ∘ discount
= MarkovStage(:z) ∘ UtilityStage ∘ WealthChangeStage(:k) ∘ ArgmaxStage(:k) ∘ TimeDiscountingStage
```

on the layout `(k, z)`.

| Stage | Role |
|---|---|
| `MarkovStage` | productivity shock, a Rouwenhorst AR(1) in logs |
| `UtilityStage` | the year's profit `z·k^θ` |
| `WealthChangeStage` | depreciation `k ↦ (1−δ)·k`; the capital grid is geometric with two nodes per year's depreciation, so the stock lands on a node |
| `ArgmaxStage` | next year's capital; the reward on `(before, after, z)` is the price of the investment (`p_s` on sales), the convex cost, and the fixed costs `F·k + (1−λ)·z·k^θ` unless the plant keeps its depreciated stock |
| `TimeDiscountingStage` | the discount factor `β` |

## Results

The parameters are the paper's estimates for the model with all frictions: `γ = 0.049`,
`F = 0.039`, `λ = 0.796`, `p_s = 0.975`, with `θ = 0.592` and `ρ_z = 0.885`.

```
  ΣΛ = 1.000000
  all frictions:         mean i/k 0.151, inaction 0.894, spikes 0.089, negative 0.017, mean k 93.1
  no fixed costs:        mean i/k 0.134, inaction 0.193, spikes 0.250, negative 0.226, mean k 118.0
  no convex cost:        mean i/k 0.308, inaction 0.890, spikes 0.079, negative 0.031, mean k 108.2
  no resale discount:    mean i/k 0.157, inaction 0.887, spikes 0.092, negative 0.021, mean k 92.9
  plant data (Cooper–Haltiwanger, LRD): mean i/k 0.122, inaction 0.081, spikes 0.186, negative 0.104
```

Inaction is `|i/k| < 0.01`, a spike `i/k > 0.2`, negative `i/k < −0.01`. Mass is conserved at one.
With all frictions the investment-rate distribution has an inaction mass and a spike tail, and
disinvestment (0.017) is rarer than spikes (0.089). Switching each friction off shows its part: the
fixed costs produce most of the inaction (0.193 without them), the convex cost keeps adjustments
small (mean i/k 0.308 without it against 0.151), and the resale discount holds down disinvestment
(0.021 without it against 0.017).

The block does not reproduce the paper's fit. At the paper's estimates and this shock process,
inaction is 0.894 against 0.081 in the data, and spikes and disinvestment are half the data's
rates or less; most of the gap is the fixed costs, since without them inaction falls to 0.193. The
qualitative shape matches the data (an inaction mass, a spike tail, fewer disinvestments than
spikes); the magnitudes do not.

Relative to the paper: there is no aggregate shock; productivity is a seven-state Rouwenhorst chain
with `σ_z = 0.30` set rather than estimated; the paper's estimates are taken as given rather than
re-estimated on this block; investment rates take values on a geometric capital grid with two nodes
per year's depreciation.

```
julia --project=. examples/cooper_haltiwanger/steady_state.jl
```
