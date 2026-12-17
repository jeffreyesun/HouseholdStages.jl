# Maćkowiak and Wiederholt (2009), "Optimal Sticky Prices under Rational Inattention"

## Mechanism

A firm sets its price p = p^A + p^I, a response to aggregate conditions plus a response to
idiosyncratic ones, and loses (B/2)·(p − p*)² in profit when it misses the profit-maximising price
p* = Δ + z. The aggregate part Δ = p + α·(q − p) depends on nominal aggregate demand q and the price
level p, with α = π̂₁₃/|π̂₁₁| the degree of real rigidity. The idiosyncratic part is z, with
π̂₁₄/|π̂₁₁| normalised to one as in the paper. The firm cannot watch both perfectly. It chooses a
signal on each, "true state plus white noise error", subject to one budget on information flow:

```
κ₁ + κ₂ ≤ κ,     κₖ = ½·log₂(prior variance / posterior variance)   (bits per period).
```

This example is the paper's Section 5, where q and z are white noise and the model solves in closed
form. Each price response is a conditional expectation, so its error is Gaussian with mean zero and
the posterior variance, and the expected loss is (B/2)·(σ²_{A|s} + σ²_{I|s}). The optimal split, the
paper's (36), gives κ₁ = κ/2 + ¼·log₂(σ_Δ²/σ_z²) between its corners, which equalises the two
posterior variances. When idiosyncratic conditions are more variable, firms attend mostly to them,
and prices respond strongly to z and weakly to Δ. The price level is p = ζ·q, and its response ζ is
the fixed point of ζ = (1 − 2^(−2κ₁))·(ζ + α·(1 − ζ)), the paper's (38). Real rigidity (small α)
feeds back: a sluggish price level makes Δ less variable, firms attend to it less, and the price
level responds less still.

## Chain

```julia
forget_agg ∘ forget_idio ∘ attend_agg ∘ attend_idio ∘ profit ∘ discount
```

over `(agg_error, idio_error)`, the firm's errors E[Δ | s₁] − Δ and E[z | s₂] − z. Both axes are
sinh-spaced on ±4 prior sds, so the nodes crowd near zero, where the posterior sds lie.

| Stage | Role |
|---|---|
| `WealthChangeStage` (`:agg_error`) | White noise makes last period's error irrelevant: the period starts at zero error. |
| `WealthChangeStage` (`:idio_error`) | The same for the idiosyncratic error. |
| `MeanPreservingSpreadStage` (`:agg_error`) | The signal on Δ: the posterior sd θ ∈ (0, σ_Δ] at cost μ·log₂(σ_Δ/θ). |
| `MeanPreservingSpreadStage` (`:idio_error`) | The signal on z: the posterior sd θ ∈ (0, σ_z] at cost μ·log₂(σ_z/θ). |
| `UtilityStage` | The period's profit loss −(B/2)·(e_A + e_I)². |
| `TimeDiscountingStage` | Discounts by β. |

Each spread stage carries the bits its signal uses, `bits_agg` and `bits_idio`, as `log₂(σ/θ*)`
over the firms choosing it.

The block composes exported stages only. The shared budget, which no stage expresses, is priced
rather than built. The firm's problem is convex: a convex loss in each posterior sd and a convex
information cost. So the budget's Lagrangian separates into one problem per signal at a shadow price
μ of a bit, and the split that uses exactly κ bits at the right μ is the constrained optimum.
`steady_state.jl` finds that μ the way an equilibrium loop finds a price, from the bits the block
reports. The cost μ·log₂(θ_prior/θ) is the Gaussian mutual information itself. It is infinite at
perfect attention and zero at none, unlike a cost rising in θ, which would make perfect attention
free. The firm chooses with all its mass at zero error, so the choice is the paper's single
allocation of attention, not one contingent on an error the firm does not see.

With white noise no period's information carries into the next. The choice is the same at every β,
so the block sets β = 0, V is one period's expected loss, and value iteration settles in two sweeps.
The price level is the paper's equilibrium object and enters the block as the prior sd
σ_Δ = (ζ + α·(1 − ζ))·σ_q.

## Results

`steady_state.jl` nests the two loops. At a guess of ζ it finds μ by false position on log μ, then
iterates ζ to its fixed point. The parameters follow the paper where it gives them: α = 0.15 and
σ_z = 10·σ_q from the benchmark economy, and σ_q = 0.025, σ_z = 0.25 from its white-noise exercise in
Section 8.1. The headline uses κ = 7 bits, with 61 nodes on each axis.

```
Maćkowiak–Wiederholt white-noise equilibrium (κ = 7.0 bits, α = 0.15, σ_z/σ_q = 10)
  ΣΛ (total mass)                          : 1.0000000000
  mean pricing error, aggregate / idio     : -3.25e-19 / +4.34e-19
  shadow price of a bit: block / B·ln2·θ²  : 1.8988e-05 / 1.8862e-05
  bits on aggregate: block / (36)          : 1.417288 / 1.417288
  bits on idiosyncratic                    : 5.582712  (79.8% of attention)
  posterior sd from Λ, aggregate / idio    : 0.005234 / 0.005250  (equal under (36))
  price response to Δ / to z               : 0.8598 / 0.9996
  price level response ζ: block / (38)     : 0.479167 / 0.479167  (1 under perfect information)

  α      κ     bits on Δ   share    ζ block    ζ (38)     |gap|
  0.15   3.0    0.00000     0.0%    0.00000    0.00000   0.0e+00
  0.15   7.0    1.41729    20.2%    0.47917    0.47917   2.3e-11
  0.15   8.0    2.15856    27.0%    0.73958    0.73958   1.5e-12
  1.00   3.0    0.00000     0.0%    0.00000    0.00000   0.0e+00
  1.00   7.0    1.83904    26.3%    0.92188    0.92188   1.3e-12
  1.00   8.0    2.33904    29.2%    0.96094    0.96094   1.5e-12
```

Mass is conserved at one and both mean errors are zero, as conditional expectations require. The
split matches (36) and the price level matches (38) to the tolerance of the root-finders. The split is
exact although the grid is not, because the grid's error is common to both signals. Linear
interpolation adds a little variance to each spread, which moves the shadow price 0.7% from its
closed form B·ln2·θ², and the sds read off Λ sit 0.3% and 0.7% above the chosen θ. Firms put 80% of
their attention on idiosyncratic conditions. Their prices take up 99.96% of an idiosyncratic shock
and 86% of a change in Δ, and the price level takes up 48% of a nominal shock.

The table shows the paper's comparative statics. More information flow raises attention to aggregate
conditions and the price level's response. Without real rigidity (α = 1) the price level responds by
92% instead of 48% at κ = 7: the feedback of strategic complementarity is what halves it. At the
benchmark's κ = 3 bits the white-noise equilibrium is the paper's corner, in which firms ignore
aggregate conditions and the price level does not move. The paper notes that white noise is the
hard case to track, since its benchmark's autocorrelated processes give far more precision per bit.
The headline therefore uses κ = 7 to show an interior split.

Relative to the paper: this is its Section 5, the white-noise case. Its main results, with
autocorrelated q and z, have prices responding slowly over many periods, as a Kalman filter learns.
There the posterior error carries from one period to the next and the signal is chosen once for a
moving process, so no per-cell choice on a stationary grid is that problem. The block builds the
case the paper solves analytically, in which attention dampens the response to aggregate shocks but
does not delay it.

## Run

```bash
julia --project=. examples/mackowiak_wiederholt_2009/steady_state.jl
```

## References

- Maćkowiak and Wiederholt (2009), "Optimal Sticky Prices under Rational Inattention," *AER* 99(3), 769–803.
- Sims (2003), "Implications of Rational Inattention," *JME* 50(3), 665–690.
