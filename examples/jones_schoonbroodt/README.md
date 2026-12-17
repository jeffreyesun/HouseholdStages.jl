# Jones and Schoonbroodt (2010) — fertility in altruistic dynasties

## Mechanism

An altruistic adult, one generation per period, earns the wage `w` and the return on inherited assets
`k`, then chooses how many children `n` to have and how much to leave each of them. Each child costs
`θ` in goods, and the parent values the children's utility with the weight `β n^{1-ε}`, which falls
per child as their number rises. Wages grow at rate `g`, and the problem is written per capita and
detrended:

    V(k) = max u(c) + β n^{1-ε} (1+g)^{1-σ} V(k')   s.t.  c + n θ + n (1+g) k' = (1+r) k + w,

with `u(c) = c^{1-σ}/(1-σ)` and `ε < σ < 1`. Where bequests are positive, the Euler equation pins the
steady-state birth rate at `n* = (β (1+r) (1+g)^{-σ})^{1/ε}`: fertility rises with the interest rate
and falls with growth, and the first-order condition for `n` then pins the bequest per child. A
dynasty richer than the steady state has more children, spreading its wealth across them.

## Chain

```julia
earn ∘ choose_n ∘ rear ∘ save ∘ weigh ∘ split ∘ forget
```

| Stage | Role |
|---|---|
| `IncomeStage` (`earn`) | Assets become cash on hand `(1+r) k + w`. |
| `ArgmaxStage` (`choose_n`) | Chooses the number of children onto the `:n` axis: zero reward where cash covers the rearing cost, ruled out where it does not. |
| `WealthChangeStage` (`rear`) | Pays the rearing cost `θ n`. |
| `ConsumptionSavingsStage` (`save`) | Chooses the total bequest and consumes the rest, discounting by `β`. |
| `PointwiseScaleStage` (`weigh`) | Multiplies the continuation by `n^{1-ε} (1+g)^{1-σ}` and the mass by `n / n̄`. |
| `WealthChangeStage` (`split`) | Divides the bequest among the children, `k' = B / (n (1+g))`. |
| `ForgetfulSumStage` (`forget`) | Collapses `:n`; the children are the next generation's adults. |

The mean birth rate `n̄` reaches the chain only through `env`. `steady_state.jl` solves `V` once (it
does not depend on `n̄`), then runs generations forward, setting each generation's `n̄` from the
previous generation's births, until the distribution of adults over assets and the birth rate are
stationary. `Λ` is the distribution of adults with mass one: the population itself grows at rate `n̄`
per generation. Prices are fixed (partial equilibrium).

## Results

```
Jones–Schoonbroodt dynasty (σ = 0.60, β = 0.50, ε = 0.50, r = 1.09, g = 0.00, θ = 0.80)
  mass(Λ)                     = 1.000000
  generations to stationarity = 22
  birth rate n̄                = 1.0910   (mean_n moment 1.0910, Euler n* 1.0920)
  mean assets per adult k     = 2.5451   (first-order condition k* 2.5668)
  mean consumption            = 2.6699
  n(k) at k = 0.98 / 2.50 / 4.03 = 0.600 / 1.085 / 1.651
Fertility comparative statics
  r = 0.90   n̄ = 0.9045   (Euler n* 0.9025)
  r = 1.09   n̄ = 1.0910   (Euler n* 1.0920)
  r = 1.30   n̄ = 1.3201   (Euler n* 1.3225)
  g = 0.00   n̄ = 1.0910   (Euler n* 1.0920)
  g = 0.20   n̄ = 0.8786   (Euler n* 0.8774)
  g = 0.40   n̄ = 0.7285   (Euler n* 0.7293)
  fertility rises with r       = true
  fertility falls with growth  = true
```

The stationary birth rate matches the Euler fertility to within the spacing of the `n` grid (0.025),
and mean assets match the bequest from the fertility first-order condition to within one percent. The
Barro–Becker comparative statics hold: fertility rises with the interest rate and falls with wage
growth, tracking `n*` at every value. Fertility rises with inherited assets, which pulls a dynasty
richer than the steady state back toward it. The household block is deterministic; the
paper's aggregate shocks enter here only as the comparative statics in `r` and `g`.

Run from the package root (about 25 seconds, mostly compilation):

    julia --project=. examples/jones_schoonbroodt/steady_state.jl
