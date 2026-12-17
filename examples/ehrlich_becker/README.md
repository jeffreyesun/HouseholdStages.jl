# Ehrlich and Becker (1972) — self-protection against a loss

## Mechanism

An infinitely lived household earns `y` each period and may suffer a loss `L`. Left alone the loss
strikes with probability `π0`. It can pay an effort cost to lower the probability of the loss
(self-protection), and it holds precautionary savings that cushion a loss when it comes.
Self-protection is a retention choice on the loss state: the household pays a convex cost `θ²/(2κ)`
to keep a share `θ` of its mass on the no-loss level, so the loss probability is `(1 − θ)·π0`.
The protection effort is chosen each period from the value gap between avoiding and suffering the
loss, which shrinks as wealth grows.

## Chain

```
reset ∘ protect ∘ receipt ∘ savings
= MarkovStage(:loss) ∘ RetentionStage(:loss) ∘ WealthChangeStage ∘ ConsumptionSavingsStage
```

on the layout `(wealth, loss)` with `loss ∈ {:none, :loss}`.

| Stage | Role |
|---|---|
| `MarkovStage` | returns every cell to `:none` at the start of the period |
| `RetentionStage` | holds a share `θ` on `:none` at effort cost `θ²/(2κ)`; the rest moves by the loss kernel, which strikes with probability `π0` |
| `WealthChangeStage` | cash on hand `(1+r)·a + y − L·1{loss}` |
| `ConsumptionSavingsStage` | next-period assets, CRRA utility |

## Results

```
  ΣΛ = 1.000000, mean wealth = 0.488
  mean protection θ = 0.389; loss rate 0.183 against 0.300 unprotected
  θ by wealth: 0.634 at a = 0.00, 0.354 at a = 0.57, 0.278 at a = 1.55 (falls with wealth: true)
  precautionary saving: mean wealth 0.488 with protection, 0.607 without it (loss rate 0.300)
  by loss size:
    L = 0.25: θ = 0.176, loss rate = 0.247, mean wealth = 0.164
    L = 0.50: θ = 0.389, loss rate = 0.183, mean wealth = 0.488
    L = 0.75: θ = 0.610, loss rate = 0.117, mean wealth = 0.690
```

Mass is conserved at one. Protection effort rises with the size of the loss and falls with wealth,
and protection substitutes for precautionary saving: a household able to protect itself holds a
fifth less wealth than one that cannot.

Relative to the paper: the model has self-protection only. Ehrlich and Becker's self-insurance —
spending that reduces the size of the loss — is absent; the loss `L` is fixed, and the household's
only cushion is precautionary saving, which is not their self-insurance. Market insurance is absent
too, so the paper's central results, on how market insurance interacts with self-protection and
self-insurance, are not reproduced. The protection effort is a utility cost rather than an
expenditure out of the budget, and the interest rate is fixed.

```
julia --project=. examples/ehrlich_becker/steady_state.jl
```
