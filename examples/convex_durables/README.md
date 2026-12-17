# Durable goods with convex adjustment costs, after Bernanke (1985)

## Mechanism

A household holds liquid wealth `b` and a durable stock `d` that depreciates at rate `δ` and yields a
service flow `d + s_0`. Each period its income moves on a persistent three-state chain; it then
chooses next period's durable `d'`, buying the gross investment `i = d' − (1−δ)d` at price one and
paying a convex adjustment cost `φ·i²`, both out of liquid wealth, and splits what is left between
consumption and liquid saving. Flow utility is CRRA over the Cobb–Douglas bundle
`c^(1−α)·(d + s_0)^α`. The convex cost makes the household close a gap between its durable and its
target only partly each period. Prices are exogenous (partial equilibrium). This is the convex-cost
stock choice of `capital_investment`, read as a household durable beside a savings choice.

## Chain

```julia
hh = shock ∘ earn ∘ choose ∘ pay ∘ setdur ∘ forget ∘ save
#  = MarkovStage(:income) ∘ IncomeStage(:liquid) ∘ ArgmaxStage(:d_choice)
#    ∘ WealthChangeStage(:liquid) ∘ WealthChangeStage(:durable)
#    ∘ ForgetfulSumStage(:d_choice) ∘ ConsumptionSavingsStage(:liquid)
```

`∘` runs the left stage first. The state is `(liquid, durable, income)` plus an auxiliary axis
`:d_choice` that holds the chosen `d'` between the choice and its commitment.

| Stage | Role |
|---|---|
| `MarkovStage(:income)` | Persistent idiosyncratic income moves. |
| `IncomeStage(:liquid)` | Cash on hand `(1+r)·b + w·y`. |
| `ArgmaxStage(:d_choice)` | Picks `d'` onto the auxiliary axis; the reward reads `liquid` and `durable` and is 0 for an affordable `d'` (outlay `i + φ·i²` at most `b − ε`), `-Inf` otherwise. |
| `WealthChangeStage(:liquid)` | Pays `i + φ·i²` out of liquid wealth, `i = d' − (1−δ)d`. |
| `WealthChangeStage(:durable)` | Sets the durable to `d'`. |
| `ForgetfulSumStage(:d_choice)` | Collapses the auxiliary axis. |
| `ConsumptionSavingsStage(:liquid)` | Chooses liquid saving `b'`, consuming `c = b − b'`, with utility over `c` and the durable service. |

## Results

Baseline (`β = 0.94`, `σ = 2`, `α = 0.30`, `δ = 0.10`, `φ = 1.0`, `r = 0.03`, `N_b = 50`,
`N_d = 30`, three income states):

```
  ΣΛ (mass conserved)    = 1.00000000
  mean liquid            = 0.8239
  mean durable           = 1.7579
  durable share of wealth = 0.6809
  mass at top durable node = 1.94e-94
  mean durable by income = [1.302, 1.818, 2.117]
  durable rising in income = true
  policy at liquid b = 9.77, middle income (d → d'): 0.00→0.81 0.43→1.11 0.66→1.24 1.00→1.37 1.53→1.88 2.32→2.58 3.54→3.19 5.40→4.86
  d'(0) = 0.811, slope of d' in d over [0, 3.54] = 0.671 (1−δ = 0.90), largest outlay / b = 0.150
  open share of durable gap, t = 1..6: [0.738, 0.588, 0.480, 0.398, 0.333, 0.275]
```

With `φ = 0.1` the mean durable is 2.330, the durable share 0.797, the mean durable by income
`[1.541, 2.305, 3.158]`, `d'(0) = 1.883` and the slope of `d'` in `d` 0.580.

Properties checked. The mean durable rises with income. Partial adjustment comes from the convex
cost itself: at liquid wealth `b = 9.77`, where the largest outlay on the durable is at most 15%
(`φ = 1`) or 23% (`φ = 0.1`) of liquid wealth, so affordability does not bind, a household with no
durable buys 0.811 at `φ = 1` and 1.883 at `φ = 0.1`, and the chosen `d'` passes through more of the
current stock at the higher cost (slope 0.671 against 0.580; a slope of `1−δ = 0.90` would be no
adjustment at all). The slopes differ less than the first-period purchases because a larger stock is
also more wealth, which raises `d'` at either cost. Across the whole population, setting every
household's durable to zero and pushing the distribution forward closes the gap to the stationary
mean durable only partly each period (0.738 still open after one period at `φ = 1`, 0.680 at
`φ = 0.1`); most households hold little liquid wealth, so paying for the durable out of it slows that
climb at either cost. No mass reaches the top durable node, so the grid does not bind.

Relative to the paper: partial equilibrium with the durable price fixed at one; a three-state income
chain; the chosen durable lies on a 30-node grid, zero and a geometric ladder of ratio `1/(1−δ)`, so
depreciated holding `(1−δ)d` is the next node down and zero investment is available everywhere
but the lowest positive node, from which the costless move is a sale to zero; affordability
(outlay at most liquid minus `ε`) is a feasibility gate on the choice, so there is no borrowing
against the durable.

Run, from the package root (about a minute):

```
julia --project=. examples/convex_durables/steady_state.jl
```
