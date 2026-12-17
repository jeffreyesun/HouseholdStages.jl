# Partial insurance of wage shocks with a progressive tax — Heathcote, Storesletten and Violante (2014, 2017)

## Mechanism

The random-walk permanent wage and the perpetual-youth demographics follow Heathcote, Storesletten
and Violante, "Consumption and Labor Supply with Partial Insurance" (AER 2014); the tax function
`λ·y^(1 − τ)` is the one of their "Optimal Tax Progressivity" (QJE 2017). Log wages are the sum of a
permanent component, a random walk on a grid of steps `±0.2`, and an iid transitory component.
Disposable income is `λ·y^(1 − τ)`, so the progressive tax passes only a share `1 − τ` of a log wage
change into log disposable income. Each period the household chooses consumption and saving: saving
smooths transitory shocks well and permanent ones hardly at all. Lives end at rate `δ` and newborns
start at the median permanent wage with no wealth, so the random walk has a stationary cross-section
across cohorts; survivors hold actuarially fair annuities. The interest rate is exogenous.

## Chain

```julia
hh = shock_z ∘ shock_ν ∘ receipt ∘ savings ∘ exit ∘ entry
```

| Stage | Exported stage | Role |
|---|---|---|
| shock_z | `MarkovStage` (`:permanent`) | Random-walk step up or down, each with probability 0.125. |
| shock_ν | `MarkovStage` (`:transitory`) | iid transitory draw: identical rows. |
| receipt | `IncomeStage` (`:wealth`) | Cash on hand `(1 + r)/(1 − δ)·a + λ·exp((1 − τ)(z + ν))`. |
| savings | `ConsumptionSavingsStage` (`:wealth`) | Next wealth; CRRA in consumption. |
| exit | `ExogenousExit` | Death at rate `δ = 0.025`. |
| entry | `EntryStage` | Newborns at zero wealth and the median permanent wage, transitory draw from its distribution. |

The savings stage carries the mass, mean log consumption and mean log disposable income by permanent
and transitory state. The pass-through of a component is the mass-weighted slope, across that
component's states, of mean log consumption on mean log disposable income.

## Results

`N_w = 200` log-spaced points on `[0, 300]`, 31 permanent states on `[−3, 3]`, 3 transitory states;
`β = 0.97`, `σ = 2`, `τ = 0.15`, `r = 0.02`. The distribution is solved to a tolerance of `1e-12`,
since deaths renew the population at only 2.5% a period.

```
ΣΛ                            = 1.000000
mean wealth                   = 1.1090
pass-through, permanent       = 0.9660   (of log disposable income)
pass-through, transitory      = 0.1048
of log wages, perm. / trans.  = 0.8211 / 0.0891   (× (1 − τ))
var log disposable income     = 0.3077   (unbounded grid: 0.3116)
var log consumption           = 0.2706
mass at each permanent end    = 0.00044 / 0.00044
mass above w_max/3 = 100      = 3.06e-06
```

Partial insurance: saving passes 97% of a permanent change in disposable income into consumption and
10% of a transitory one; the tax cuts both to 82% and 9% of the change in log wages.

The grids are wide enough that their edges shape little: each reflecting end of the permanent grid
holds 0.044% of the mass, wealth above 100 holds 3·10⁻⁶, and var log disposable income is within
1.3% of its value on an unbounded permanent grid, `(1 − τ)²·(2·0.125·0.2²/δ + var ν)`.

## Relative to the paper

The 2014 paper's household is a family that pools an insurable wage component and chooses hours, and
in its equilibrium the bond is not traded. Here labor supply is exogenous, the iid transitory
component is insured only by saving at an exogenous `r` with no borrowing, and the economy is in
partial equilibrium. The tax applies to total wage income `exp(z + ν)` with `λ = 1`, and the
permanent random walk is a discrete walk on a grid, reflected at its ends.

## Run

```bash
julia --project=. examples/hsv_2009/steady_state.jl
```
