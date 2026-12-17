# Campbell and Viceira (1999; 2002, ch. 4) — predictable returns and intertemporal hedging

## Mechanism

An infinitely lived investor with no labor income consumes out of its wealth and splits its saving
between a riskless asset with gross return R_f and stocks. The expected excess return on stocks,
x_t, varies over time:

```
R_{t+1} − R_f = x_t + u_{t+1},        x_{t+1} = x̄ + φ·(x_t − x̄) + η_{t+1},
```

The return shock u and the predictor shock η are jointly normal and negatively correlated
(ρ < 0), so a poor return today comes with higher expected returns from tomorrow on. The
investor's state is (wealth, x). Its risky share θ(x) has two parts. The myopic part tracks x: it
is the share that solves the one-period problem. The intertemporal hedging part exists because
stocks pay off when future investment opportunities get worse. An investor more risk averse than
a log investor therefore holds more stocks than the one-period problem asks for. With ρ = 0, or
with log utility, the hedging part is zero.

The paper's investor has Epstein–Zin utility. The block uses its power-utility case ψ = 1/γ, because
no stage applies a power certainty equivalent; [`epstein_zin`](../epstein_zin/) applies one by hand.
The hedging demand survives this restriction: in the paper's solution the share depends on ψ only
through the mean consumption–wealth ratio. Investors die at rate δ and are replaced by newborns, as
in [`merton`](../merton/). This gives wealth a stationary cross-section. Survivors hold fair
annuities, so every return is grossed up by 1/(1 − δ). In the paper x is an aggregate state, so the
stationary distribution's x-marginal reads as the long-run frequency of each x for one investor. The
"mean share under Λ" below is the paper's mean allocation, taken over that frequency.

## Chain

```julia
hh = savings ∘ share ∘ draw ∘ returns ∘ forget_share ∘ predictor ∘ forget_draw ∘ exit ∘ entry
```

over `(wealth, x)`. Within the period the block adds two axes: `θ`, a grid of risky shares on
[0, 2], and `s`, the nodes of the joint shock.

| Stage | Exported stage | Role |
|---|---|---|
| savings | `ConsumptionSavingsStage` (`:wealth`) | Consumption and saving, CRRA γ, by the endogenous-grid method. Carries mass and consumption by `(wealth, x)`. |
| share | `ArgmaxStage` (`:θ`, one level to 81) | The risky share, chosen at (b', x) against next period's value. |
| draw | `MarkovStage` (`:s`, one level to 15) | The joint shock (u, η), on a tensor Gauss–Hermite rule over its Cholesky factors (5 × 3 nodes). Carries mass and the mass-weighted share by `(wealth, x)`. |
| returns | `WealthChangeStage` | b' ↦ b'·(R_f + θ·(x + u_s))/(1 − δ). |
| forget_share | `ForgetfulSumStage` (`:θ`) | Drops the share. |
| predictor | `DeterministicContinuousStage` (`:x`) | x ↦ x̄ + φ·(x − x̄) + η_s, mass split between the bracketing nodes. |
| forget_draw | `ForgetfulSumStage` (`:s`) | Drops the shock node. |
| exit | `ExogenousExit` | Death at rate δ = 0.05. |
| entry | `EntryStage` | Newborns at wealth one, spread over x by its unconditional normal distribution. |

The share is a level of the `θ` axis, so it stays on the cell while the shock is drawn. One choice
therefore faces the return and the next x together, and their correlation is what makes the
hedging demand. Making the moments of `GaussianLoadingStage` vary with x would not give this
model. That stage draws its return independently of everything that follows, so a predictor moved
by a later stage would be uncorrelated with the return, and the share would be myopic. It would
capture market timing, but not the hedging this paper is about. The cost of the discrete share is
precision: the share is read on a grid of step 0.025.

## Results

The calibration is annual and chosen for illustration; it is not the paper's table: β = 0.97,
γ = 4, R_f = 1.02, x̄ = 0.06, σ_u = 0.16, σ_x = 0.03 (the unconditional sd of x), φ = 0.9, ρ = −0.9.
The wealth grid has 300 geometric points on [0.03, 30], and x has 15 points on x̄ ± 3σ_x. The
driver solves the block twice, at ρ = −0.9 and at ρ = 0. It reads each share policy on the occupied
wealth nodes in [0.25, 7.5], and compares both against the one-period share computed directly on
the block's own shock nodes.

```
ΣΛ = 1.0000000000 (ρ = -0.90),  1.0000000000 (ρ = 0)
mean wealth = 1.7600;  x under Λ: mean 0.0600, sd 0.0314
share spread across wealth, max over x: 0.050 (ρ = -0.90), 0.025 (ρ = 0)
     x     mass   myopic   ρ = 0   ρ = -0.9  hedging   c/w
-0.030   0.0034   0.000   0.000     0.000    0.000  0.0789
-0.017   0.0084   0.000   0.000     0.000    0.000  0.0796
-0.004   0.0205   0.000   0.000     0.099    0.099  0.0806
 0.009   0.0433   0.086   0.100     0.225    0.140  0.0820
 0.021   0.0771   0.213   0.200     0.373    0.160  0.0839
 0.034   0.1154   0.341   0.375     0.500    0.159  0.0863
 0.047   0.1481   0.467   0.475     0.675    0.208  0.0891
 0.060   0.1674   0.592   0.575     0.822    0.230  0.0925
 0.073   0.1481   0.716   0.700     0.946    0.230  0.0964
 0.086   0.1154   0.838   0.850     1.075    0.237  0.1007
 0.099   0.0771   0.957   0.950     1.216    0.259  0.1055
 0.111   0.0433   1.075   1.075     1.297    0.223  0.1107
 0.124   0.0205   1.190   1.200     1.420    0.230  0.1160
 0.137   0.0084   1.303   1.300     1.454    0.151  0.1210
 0.150   0.0034   1.415   1.399     1.497    0.082  0.1253
ρ = 0 block vs myopic share: max |gap| = 0.034
mean share under Λ: total 0.798, myopic 0.591, hedging 0.207 (26% of total)
```

- Mass is conserved: newborns replace the dead exactly.
- The share is flat in wealth to within one or two grid steps, as homotheticity requires. The
  floor of the wealth grid acts as a borrowing limit and bends the share below w = 0.25, so the
  profiles are read above it.
- With ρ = 0 the block reproduces the one-period share at every x to within 0.034, which is about
  one grid step. That error comes from interpolating V ∝ w^(1−γ) linearly between wealth nodes.
- With ρ = −0.9 the investor holds more stocks at every x where the one-period share is interior,
  and even some where x < 0, where a myopic investor holds none. Hedging adds about 0.2 to the
  mean share. The hedging part shrinks at the two ends of the x grid, where the next x is clamped
  and the predictor varies less.
- The consumption–wealth ratio rises with x. With ψ = 1/γ < 1 the income effect of better
  opportunities dominates, which is the paper's sign.
- At γ = 1 (log) and ρ = −0.9, the block's share matches the one-period log share at every x to
  within 0.028: the hedging demand vanishes. This run is not part of the driver.

## Run

```bash
julia --project=. examples/campbell_viceira/steady_state.jl
```

The driver takes about a minute and a half, most of it in the two solves.
