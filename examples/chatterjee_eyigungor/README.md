# Chatterjee and Eyigungor (2012) — long-term sovereign debt and default

## Mechanism

A sovereign with a stochastic endowment `y` owes a stock `b` of long-term bonds. Each quarter a
share `λ` of the stock matures and the rest pays a coupon `κ`. In good standing the sovereign
chooses to repay or default; repaying, it chooses next period's stock `b'` and consumes

```
c = y − (λ + (1−λ)κ)·b + q(b', y)·(b' − (1−λ)b)
```

Default discharges the debt and excludes the sovereign, who loses output `max(0, d0·y + d1·y²)`,
until it is readmitted with probability `ψ`. Risk-neutral lenders price the bond by default risk
and by the resale value of the stock that does not mature, which depends on the issuance `b''`
chosen next period:

```
q(b', y) = E[ (1 − D(b', y')) · (λ + (1−λ)(κ + q(b'', y'))) | y ] / (1 + rf)
```

The schedule `q` is the caller's fixed point, solved in `steady_state.jl` by damped repricing; the
default probability is read off the block's `by = (:debt, :y)` moments, and the issuance policy by
pushing unit masses through the named issuance stage with `forward!`.

## Chain

```
shock ∘ default ∘ discharge ∘ issue ∘ readmit
```

| Step | Stage | Role |
|---|---|---|
| shock | `MarkovStage` on `:y` | Rouwenhorst endowment shock |
| default | `LogitChoiceStage` on `:status` | repay or default under a small taste shock; status 1 good, 2 excluded, 3 defaulted this period |
| discharge | `WealthChangeStage` on `:debt` | a defaulter's debt is set to zero |
| issue | `LogitChoiceStage` on `:debt` ∘ `TimeDiscountingStage` | choice of `b'` at cost `−u(c)`, the price read from `env.q`; an excluded sovereign holds `b' = 0` |
| readmit | `MarkovStage` on `:status` | readmission with probability `ψ`; a defaulter becomes excluded |

## Results

Quarterly calibration of the paper (`β = 0.954`, `σ = 2`, `rf = 0.01`, `λ = 0.05`, `κ = 0.03`,
`ψ = 0.0385`, `d0 = −0.188`, `d1 = 0.246`, `ρ_y = 0.948`); 9 endowment states, 80 debt nodes,
taste-shock scales `ε_D = ε_b = 0.01`. The `q` fixed point converges in 156 iterations.

| | |
|---|---|
| ΣΛ | 1.000000 |
| debt / annual output | 0.148 |
| default rate, annual, of sovereigns in good standing | 0.0535 |
| excluded share | 0.262 |
| mass at the top debt node | 5.6e-06 |
| mean spread, at the stock issued to | 732 bps |

Spreads in basis points (99999 marks debt lenders will not buy):

| `b'` | `y = 0.83` | `y = 1.00` | `y = 1.20` |
|---|---|---|---|
| 0.20 | 409 | 294 | 205 |
| 0.41 | 535 | 343 | 228 |
| 0.61 | 933 | 424 | 259 |
| 0.81 | 99999 | 618 | 303 |
| 0.99 | 99999 | 1440 | 365 |

Properties checked: the bond price falls with debt at every endowment, and rises with the
endowment at every debt level from the second endowment state up, so spreads are countercyclical.
Between the two lowest states the price is reversed for `b'` in [0.12, 0.49]. The sovereign
borrows less at the lowest endowment: from a stock of 0.41 it moves to a mean stock of 0.430,
against 0.448 at the second state, and its issue sells at `q = 1.088` against 1.059. A bond held
by a sovereign that will borrow less faces less dilution and less future default risk, so it is
worth more. The debt grid's cap does not bind: the mass at its top node is
5.6e-06. Debt is lower than in the paper.

## Relative to the paper

Small extreme-value taste shocks on the default and issuance choices smooth both policies, which
the bond-price fixed point needs to converge; the paper's i.i.d. output shock is absent. The
endowment is a 9-state Rouwenhorst chain and the debt grid has 80 nodes up to 1.6 quarterly mean
outputs. Lenders are risk-neutral at a fixed `rf`, and the solution is the stationary distribution
of this partial equilibrium.

```
julia --project=. examples/chatterjee_eyigungor/steady_state.jl
```
