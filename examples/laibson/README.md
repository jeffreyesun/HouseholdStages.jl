# Laibson (1997), "Golden Eggs and Hyperbolic Discounting"

Only the decision side ships: Section IV.A's consumer, whose selves use an illiquid asset to limit
what later selves can spend. At δR = e^{ρg} the normalised illiquid wealth a consumer starts with is
the one it keeps, so the block selects no one distribution, and no Jacobians are claimed.

## Mechanism

Income is deterministic, ȳ·e^{gt} in odd periods and y̲·e^{gt} in even ones. Assets x (liquid) and
z (illiquid) both pay R; a period's consumption is bounded by c_t ≤ y_t + R·x_{t−1}, and what is left
of all wealth is split into x_t, z_t ≥ 0. Self t maximises u(c_t) + βδ·W_{t+1}, W the long-run value
u + δ·W′, and the selves play the subgame-perfect equilibrium, here as the limit of the finite game.
The parameters are Figure II's: β = 0.6, R = 1.04, g = 0.02, ȳ = 1, y̲ = 0.8, z0 = 3, x0 = 0, with
log utility and δ = e^g/R. The block is the economy normalised by e^{gt}, R̃ = R·e^{−g}.

## Chain

```julia
period = save ∘ lock ∘ free ∘ take ∘ turn ∘ earn     # then, by hand, W = (V − (1 − β)·log c)/β
```

| Stage | Role |
|---|---|
| `ConsumptionSavingsStage(:liquid)` | Cash on hand m to the cash left, under βδ; the bottom node, zero, is the liquidity corner. |
| `WealthChangeStage(:illiquid)` | Everything saved into the illiquid asset, with next period's return: a ↦ R̃·(a + ℓ). |
| `ContinuousArgmaxStage(:liquid)` | Next period's liquid wealth R̃·x, at most what was saved, chosen under W′. |
| `WealthChangeStage(:illiquid)` | Takes it out of the illiquid asset. |
| `MarkovStage(:income)` | Alternates the income. |
| `WealthChangeStage(:liquid)` | Adds next period's income to its liquid wealth. |

The block composes exported stages only. It is a semi-example in that the driver runs the period's
`backward!` by hand: the stages pass back each self's own value V, maximised under βδ, and the self
before it needs W, which the driver recovers between passes from V and the policy read off the
consumption stage. It also follows one consumer along the solved policies, and pushes a unit mass
through `forward!`. The grids share the step 0.2/40, so the income and the transfer land on nodes;
cash on hand runs over [0.8, 1.6] and illiquid wealth over [0, 4].

## Results

`steady_state.jl` runs in about a minute.

```
Laibson IV.A: β = 0.60, R = 1.04, g = 0.02, δ = 0.980963, ȳ = 1.0, y̲ = 0.8, x0 = 0; 161 × 801 nodes, step 0.0050
961 passes; consumption at the liquidity corner on 83.0% of the cells
normalised path from period 1, odd periods first:
  z0    c odd range        c even range        exhausting   printed      max |c − m|   a, periods 1 and 59   R̃·z0
  3.0   1.00000–1.00000   0.91750–0.91750   0.91757      0.91314      0.0e+00       3.05822, 3.06193      3.05822
  2.0   1.00000–1.00000   0.87750–0.87925   0.87838      0.87542      0.0e+00       2.03881, 2.07741      2.03881
slope of Δ ln c on Δ ln y over 60 periods (the paper's, at z0 = 3: .40):
  z0 = 3.0: path 0.3859, exhausting 2-cycle 0.3855, printed 2-cycle 0.4072
  z0 = 2.0: path 0.5842, exhausting 2-cycle 0.5811, printed 2-cycle 0.5962
unit mass at (1.000, 3.060), odd: mass 1.000000000000000, 1.000000000000000; mean a 3.00188, 3.06014 after one and two periods
```

Odd-period consumption is income, and consumption equals cash on hand in every period, as Lemma 3
says. From z0 = 3, even-period consumption is y̲ + z0·(R̃² − 1) to within 1e-4, and the illiquid wealth
at each odd start stays at R̃·z0. The paper's printed path, y̲ + z0·(1 − e^{2g}/R²), leaves
z0·(1 − 1/R̃²) of wealth unconsumed; its 2-cycle gives 0.407 against the paper's .40, the block's
path 0.386.
From z0 = 2 the illiquid wealth stays near R̃·2 rather than moving to z0 = 3's level; it drifts by
1.9% over 59 periods at this step. The pushed mass is conserved.

Relative to the paper:

- Table I's economy, with instantaneous credit and one asset, is not built. There consumption is
  interior, and the same hand loop did not converge to the proof's λ = (1 − δ)/(1 − δ + βδ): by the
  parabola or the endogenous grid, on 400 to 1,600 nodes, it kept moving or settled on a policy far
  from it.
- The general equilibrium that pins R and capital, Propositions 1 and 5, is not built.
- Utility is log; the paper allows any ρ with δR = e^{ρg}.

## Run

```bash
julia --project=. examples/laibson/steady_state.jl
```

## References

- Laibson (1997), "Golden Eggs and Hyperbolic Discounting," *Quarterly Journal of Economics* 112(2),
  443–477. Section II, Section IV.A and Figure II, Lemma 3, Section IV.E and Table I.
