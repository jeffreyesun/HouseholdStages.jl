# Gertler and Karadi (2011) — the banker's leverage choice

## Mechanism

A banker with net worth `n` takes deposits at the riskless gross rate `R` and holds assets
earning `R_k`. Each period it chooses leverage `φ` (assets over net worth), which moves net
worth to `n' = [(R_k − R)·φ + R]·n`. It survives to the next period with probability `σ`; an
exiting banker pays its net worth to the household, and new bankers enter at startup net worth
`n₀`, so the mass of bankers stays 1. A banker can divert a share `θ` of its assets, so
depositors lend only while `θ·φ·n ≤ V(n)`. With a positive spread the risk-neutral banker
wants as much leverage as it can get, so this incentive constraint binds and sets leverage.
The block takes the leverage cap `φ̄` from `env`; the caller closes the constraint by setting
`φ̄ = V(n)/(θ·n)` from the solved value and iterating. The spread `R_k − R` is the caller's.

## Chain

```
choose ∘ invest ∘ forget ∘ discount ∘ exit ∘ entry
= ArgmaxStage(:lev_choice) ∘ WealthChangeStage(:wealth) ∘ ForgetfulSumStage(:lev_choice)
  ∘ TimeDiscountingStage ∘ ExogenousExit ∘ EntryStage
```

| Stage | Library stage | Role |
|---|---|---|
| choose | `ArgmaxStage` on `:lev_choice` | Picks leverage as a share of the cap `φ̄` from `{0, 0.25, …, 1.5}`; shares above 1 carry reward `−Inf`, so the incentive constraint rules them out. |
| invest | `WealthChangeStage` on `:wealth` | `n ↦ [(R_k − R)·share·φ̄ + R]·n`, reading the chosen share and `env`. Mean leverage and the share at the cap are measured at its start. |
| forget | `ForgetfulSumStage` on `:lev_choice` | Collapses the choice axis. |
| discount | `TimeDiscountingStage` | Discounts at `β`. |
| exit | `ExogenousExit` | Survival `σ`; an exiting banker's value is its net worth `n`, paid to the household. |
| entry | `EntryStage` | Mass `1 − σ` of new bankers at `n₀`. |

Backward, the chain gives `V(n) = max_φ β·[(1 − σ)·n' + σ·V(n')]`, GK's banker objective.
Net worth sits on a log-spaced grid from `n₀` to `10⁸·n₀`; growth at `σ·g < 1` per quarter
gives a Pareto tail of exponent about 1.4, which the grid top holds.

## Results

Quarterly calibration: `β = 0.99`, `σ = 0.972`, `θ = 0.381`, spread 100bp annual,
`R = 1/β`, 700 net-worth points.

```
cap iterations / VFI iters / Λ iters : 35 / 108 / 965
mass ΣΛ                              : 1.00000000
mass at the grid top (n = 1e+08 n₀)  : 5.20e-12
leverage cap φ̄ (fixed point)         : 4.084790
GK closed form η/(θ−ν)               : 4.084791
mean chosen leverage                 : 4.084790
share of bankers at the cap          : 1.000000
V/n at n₀ ; θ·φ̄                      : 1.556305 ; 1.556305
V/n range for n ≤ 1000 n₀            : [1.556281, 1.556305]
shadow value of net worth Ω          : 1.5407
gross return on net worth            : 1.02031 per quarter
mean net worth E[n]                  : 3.3903
law-of-motion mean (1−σ)n₀/(1−σg)    : 3.3916
```

The property checked is GK's aggregation result. Every banker chooses leverage at the cap, so
the incentive constraint binds. The franchise value per unit of net worth `V/n` is the same for
every banker (it varies by less than 2·10⁻⁵ over three decades of `n`; the residual is the
grid top's truncation of the linear value). The converged cap matches GK's closed form
`φ = η/(θ − ν)`, with `ν = βΩ(R_k − R)`, `η = βΩR` and `Ω = 1 − σ + σθφ`, to six digits.
Mean net worth matches the aggregate law of motion `N' = σ·g·N + (1 − σ)·n₀`.

Run from the package root (about 35 seconds, most of it compilation):

```bash
julia --project=. examples/gertler_karadi/steady_state.jl
```
