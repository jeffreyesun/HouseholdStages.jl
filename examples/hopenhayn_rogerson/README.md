# Hopenhayn and Rogerson (1993): job security and firm dynamics

## Mechanism

A firm carries its productivity and last period's workforce into the period. It chooses this
period's employment, paying a tax of τ wages for every worker it lets go, produces with decreasing
returns, pays wages and a fixed operating cost, and then decides whether to stay in business; a
firm that exits fires its whole workforce and pays the tax on it. Entrants pay an entry cost, start
with no workers and draw productivity from the invariant distribution. The tax opens an inaction
band: a firm hit by a bad shock keeps workers it would otherwise shed, and, anticipating that,
hires less after a good one. Free entry pins the wage, so the tax is paid in part through a lower
wage; the household, whose utility is log C − A·N, supplies less labour at that wage, and the mass
of entrants adjusts until goods and labour markets clear.

## Chain

```
entry ∘ hire ∘ set_n ∘ forget ∘ exit ∘ disc ∘ shock
```

| Stage | Library stage | Role |
|---|---|---|
| entry | `EntryStage` | Adds entrants with no workers and productivity drawn from the invariant distribution. |
| hire | `ArgmaxStage` onto an auxiliary employment-choice axis | Chooses employment; the reward is output less wages, the fixed cost and the firing tax on the workers let go. Carries the turnover moments and output. |
| set_n | `WealthChangeStage` on the employment axis | Commits the chosen employment. |
| forget | `ForgetfulSumStage` on the employment-choice axis | Sums the auxiliary axis away. |
| exit | `EndogenousExit` | Stays when the continuation beats exiting, whose value is the firing tax on the whole workforce. Carries the mass, employment and productivity entering and leaving. |
| disc | `TimeDiscountingStage` | Discounts at β = 1/(1 + r). |
| shock | `MarkovStage` on the productivity axis | Tauchen AR(1) in log productivity. |

The outer loop in steady_state.jl closes the model. It bisects on the wage until an entrant's
expected value equals the entry cost. At that wage the household's first-order condition sets
consumption to w/A, and consumption equals output less the fixed and entry costs (the firing tax is
rebated lump sum); since the firm block is linear in the entrant mass, it is solved for one entrant
and every aggregate is scaled by the entrant mass that satisfies this condition. A is set so that
employment is 0.6 without the tax and held fixed when the tax is imposed.

## Results

θ = 0.64, c_f = 0.40, c_e = 1.0, r = 0.05, log productivity AR(1) with ρ = 0.9 and σ = 0.2 on 51
Tauchen states, 40 employment nodes up to 24 workers:

```
  firing tax τ = 0.00 (in wages per worker fired)
    free-entry wage        = 1.0443
    exits per entrant      = 0.9999
    employment per firm    = 1.1434
    job reallocation rate  = 0.5067
    incumbents keeping n   = 0.1587
    exit rate              = 0.1465
    mean z, exiters / all  = 0.7885 / 1.5109
    entrant mass M         = 0.0769
    firms                  = 0.5248
    employment N           = 0.6000
    output Y               = 0.9759
    consumption C          = 0.6891
  firing tax τ = 1.00 (in wages per worker fired)
    free-entry wage        = 0.9255
    exits per entrant      = 0.9999
    employment per firm    = 1.1498
    job reallocation rate  = 0.1822
    incumbents keeping n   = 0.6643
    exit rate              = 0.1081
    mean z, exiters / all  = 0.7374 / 1.4646
    entrant mass M         = 0.0525
    firms                  = 0.4853
    employment N           = 0.5580
    output Y               = 0.8573
    consumption C          = 0.6107
    welfare vs τ = 0       = -5.55% of consumption
```

Mass balances in both steady states: exits equal entrants. A firing tax of one year's wages cuts
job reallocation from 51% to 18% of employment and raises the share of incumbents that leave their
workforce unchanged from 16% to 66%, the inaction band of the paper. It also weakens selection:
the exit rate falls from 14.7% to 10.8%, firms exit at a lower productivity (mean 0.74 against
0.79), and the mean productivity of operating firms falls from 1.51 to 1.46. Free entry passes the
tax to workers through a wage 11% lower; the household supplies less labour at that wage, and in
general equilibrium employment falls by 7% (0.600 to 0.558), output by 12% and consumption by 11%.
The tax costs the household 5.55% of consumption in every period, the paper's result that firing
taxes lower employment and welfare.

Relative to the paper: employment sits on a 40-node grid, the exit decision follows production
rather than preceding it, and the parameters are illustrative rather than calibrated to the US plant
data, so the employment and welfare losses are larger than the paper's.

## Run

```
julia --project=. examples/hopenhayn_rogerson/steady_state.jl
```
