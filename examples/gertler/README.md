# Gertler (1999) — workers retire, retirees die

## Mechanism

A household is a worker or a retiree. A worker earns the wage, never dies, and retires with
probability `1 − ω` each period; a retiree earns a pension of 20% of the wage and survives with
probability `γ`. Each period the household chooses consumption and saving. Workers save against a
retirement of uncertain onset; retirees hold actuarially fair annuities, earn `(1 + r)/γ` on their
wealth, and run it down over a horizon of expected length `1/(1 − γ)`, so they consume a larger share
of an extra unit of wealth. Dead retirees are replaced by newborn workers at zero wealth, which holds
the population at one. The interest rate and the wage are exogenous.

## Relative to the paper

Gertler's households have risk-neutral Epstein–Zin preferences, the device on which his aggregation
and his linear decision rules rest. Here they have CRRA expected utility instead: a stage chain adds
flow utility to a discounted expected continuation and cannot apply the CES time aggregator to that
expectation; [`epstein_zin`](../epstein_zin/) applies it by hand. Prices `r` and `w` are fixed,
there is no capital market clearing, and there is no government; the pension is a fixed share of the
wage. With CRRA utility and a borrowing limit, workers hold precautionary savings and wealth differs
across households of the same status, a heterogeneity Gertler's model does not have.

## Chain

```julia
hh = receipt ∘ savings ∘ retire ∘ exit ∘ entry
```

| Stage | Exported stage | Role |
|---|---|---|
| receipt | `IncomeStage` (`:wealth`) | Cash on hand `(1 + r)/s·a + w·1{worker} + pension·1{retiree}`, with `s` the status's survival rate. |
| savings | `ConsumptionSavingsStage` (`:wealth`) | Next wealth; CRRA in consumption. |
| retire | `MarkovStage` (`:status`) | Worker to retiree with probability `1 − ω`; retirement is absorbing. |
| exit | `ExogenousExit` | Survival by status: one for a worker, `γ` for a retiree. |
| entry | `EntryStage` | Newborn workers at zero wealth, mass `1/(1/(1 − ω) + γ/(1 − γ))`. |

Retirement comes after saving and before death, so the status that sets survival in `exit` is the
status that earns the annuity premium at the next `receipt`. The savings stage carries mass, cash on
hand and consumption by wealth node and status; the marginal propensity to consume is the
mass-weighted slope of consumption on cash on hand across occupied nodes.

## Results

`N_w = 120` log-spaced points on `[0, 40]`; `β = 0.96`, `σ = 2`, `ω = 0.975`, `γ = 0.90`, `r = 0.03`,
`w = 1`.

```
ΣΛ                          = 1.000000
workers / retirees          = 0.8163 / 0.1837   (theory 0.8163 / 0.1837)
mean wealth worker / retiree = 3.2971 / 3.0674
retirees' share of wealth    = 0.1731
MPC worker / retiree        = 0.0957 / 0.1339
```

The population splits between workers and retirees exactly as the two hazards imply, and retirees,
with the shorter horizon, have the higher marginal propensity to consume: 0.134 against 0.096.

## Run

```bash
julia --project=. examples/gertler/steady_state.jl
```
