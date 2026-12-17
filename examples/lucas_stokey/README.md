# Lucas and Stokey (1987)

## Mechanism

Each period the household chooses two goods and its bond holdings. Money earns no interest, so a
unit of the cash good `c₁` costs `1 + i` units of the credit good `c₂`, `i = (1 + r)(1 + π) − 1` the
nominal rate, and inflation taxes the cash good only. With `i > 0` no household holds idle money, so
real money demand equals the cash good. After this period's income draw, the household picks `c₁`
on a grid of levels, pays `(1 + i)·c₁` out of current cash on hand, and splits the rest between the
credit good and bonds under idiosyncratic income risk. The real return `r` and the wage are fixed
(partial equilibrium); the inflation rate `π` is a parameter.

Relative to the paper: in Lucas and Stokey the money that buys the cash good is acquired at the
previous asset market, before the period's state is known. Here `c₁` is chosen after the income
shock and paid out of current cash on hand, so it follows the shock, money is not a state, and the
cash-in-advance timing is gone: the cash good is a second good at the static relative price
`1 + i`. The model therefore shows the inflation tax on the cash good, not the effects of committing
money balances before the state is revealed.

## Chain

```
MarkovStage(:income) ∘ IncomeStage ∘ ArgmaxStage(:cash) ∘ WealthChangeStage
  ∘ UtilityStage ∘ ForgetfulSumStage(:cash) ∘ ConsumptionSavingsStage
```

| Stage | Role |
|---|---|
| `MarkovStage(:income)` | Three-state persistent income shock. |
| `IncomeStage` | Bonds to cash on hand, `(1 + r)·a + w·y`. |
| `ArgmaxStage(:cash)` | Chooses the cash good `c₁` onto the auxiliary `:cash` axis; a level whose cost `(1 + i)·c₁` leaves less than `ε` of cash on hand is ruled out. |
| `WealthChangeStage` | Debits the cash good's cost, `x ↦ x − (1 + i)·c₁`. |
| `UtilityStage` | Pays the cash good's flow utility `α·u(c₁)`. |
| `ForgetfulSumStage(:cash)` | Collapses the `:cash` axis. |
| `ConsumptionSavingsStage` | Splits what is left between the credit good `c₂`, with utility `(1 − α)·u(c₂)`, and next period's bonds. |

## Results

At `β = 0.95`, log utility in each good, `α = 0.5`, `r = 0.02`, across inflation rates
`π = 0, 0.10, 0.25` (nominal rates `i = 0.020, 0.122, 0.275`):

| π | ΣΛ | mean bonds | cash good C1 | credit good C2 | C1/C2 | first-order condition |
|---|---|---|---|---|---|---|
| 0.00 | 1.00000000 | 0.7680 | 0.4963 | 0.5091 | 0.9749 | 0.9804 |
| 0.10 | 1.00000000 | 0.7655 | 0.4518 | 0.5084 | 0.8885 | 0.8913 |
| 0.25 | 1.00000000 | 0.7684 | 0.3975 | 0.5086 | 0.7815 | 0.7843 |

The property checked: inflation taxes the cash good only, so `C1/C2` falls in the nominal rate and
tracks the intratemporal first-order condition `c₁/c₂ = (α / ((1 − α)(1 + i)))^(1/σ)` within the
cash-good grid's spacing, while the credit good stays put. Real money demand, equal to `C1`, falls
by a fifth between `π = 0` and `π = 0.25`. The three solves take about 30 seconds.

```
julia --project=. examples/lucas_stokey/steady_state.jl
```
