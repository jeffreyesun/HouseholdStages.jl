# Epstein and Zin (1989), "Substitution, Risk Aversion, and the Temporal Behavior of Consumption and Asset Returns: A Theoretical Framework"

Only the decision side ships: Section 5's consumption and portfolio problem with i.i.d. returns. Log
wealth is a random walk and, normalised by wealth, the agent has no state, so there is no steady
state, and no Jacobians, which are taken around one.

## Mechanism

An agent with wealth x and no labor income consumes c and invests the rest at shares ω in the unit
simplex, x' = (x − c)·ω'r (5.1), and values plans recursively (5.3):

    J(x) = max_{c, ω} [c^ρ + β·μ(J(x'))^ρ]^{1/ρ},        μ(X) = (E X^α)^{1/α}.

The elasticity of intertemporal substitution is 1/(1 − ρ) and relative risk aversion 1 − α. With
i.i.d. returns the paper's solution is J = A·x (5.4), the share maximising μ(ω'r) (5.6), and
c = a·x with 1 − a = (β·μ*^ρ)^{1/(1−ρ)} and A = a^{(ρ−1)/ρ} (5.7–5.8). Here there are two assets, a
riskless return R_f = 1.10 and a risky one paying 1.005 or 1.245 with equal probability; β = 0.95
and ρ = −1 (EIS 0.5). Theorem 5.1(b) holds: β·r̲^ρ = 0.95/1.005 < 1.

## Chain

```julia
save                                                          # then, by hand, μ^ρ/ρ from E[J'^α]/α
invest = pick ∘ draw ∘ scale ∘ grow ∘ forget_share ∘ forget_ret   # fed (J/x)^α/α
```

| Stage | Role |
|---|---|
| `ConsumptionSavingsStage` | Cash on hand x to savings s, utility c^ρ/ρ, by the endogenous-grid method. |
| `ArgmaxStage(:share)` | The risky share ω on 1,001 points of [0, 1]. |
| `MarkovStage(:ret)` | Draws the risky return. |
| `PointwiseScaleStage` | Multiplies the value by x'^α = (s·ω'r)^α, mass untouched. |
| `WealthChangeStage` | x' = s·(R_f + ω·(r − R_f)). |
| `ForgetfulSumStage` ×2 | Sums out the share and the return. |

The block composes exported stages only. It is a semi-example in that the driver runs each part's
`backward!` and `forward!` by hand and applies the certainty equivalent's transforms between them,
since no stage applies a power certainty equivalent: `invest` returns E[J'^α]/α, maximised over
the share; it becomes μ^ρ/ρ for `save`, whose value J^ρ/ρ gives J. `invest` is fed (J/x)^α/α and the
scale stage restores x'^α, so the stages interpolate a nearly flat function of wealth. Without the
scale stage, at relative risk aversion 5, the chosen share ranges over 0.358–0.431 on wealth in
[1, 100] against 0.391. The savings grid is the cash grid [0.1, 1000] divided by the lowest and
highest returns, so every x' lands on the cash grid.

## Results

800 log-spaced wealth nodes; `steady_state.jl` runs in about 40 seconds.

```
Epstein–Zin, i.i.d. returns: EIS 0.50, β = 0.95, R_f = 1.100, r = [1.005, 1.245]; 800 wealth nodes, 1001 shares
on wealth in [1, 100]:
  RRA   passes   a          c/x min    c/x max    gap       ω*        share min  share max  gap       J/x gap
  3        396   0.074082   0.074045   0.074103   3.7e-05   0.65456   0.6540     0.6550     5.6e-04   5.7e-04
  5        394   0.072717   0.072685   0.072727   3.2e-05   0.39083   0.3900     0.3910     8.3e-04   4.6e-04
  10       394   0.071697   0.071671   0.071711   2.6e-05   0.19464   0.1940     0.1950     6.4e-04   3.4e-04
runs of nodes around wealth 10 within tolerance, and a unit mass at wealth 10 pushed one period:
  RRA   c/x within 5e-3      share within 1e-3    mass saved          mass next           mean x' pushed   by the law
  3     [0.126,  632.05]   [0.569,  143.61]   1.000000000000000   1.000000000000000   10.3110260398     10.3110260398
  5     [0.109,  665.75]   [0.463,  188.01]   1.000000000000000   1.000000000000000   10.2651795069     10.2651795069
  10    [0.109,  701.25]   [0.178,  269.88]   1.000000000000000   1.000000000000000   10.2306958991     10.2306958991
```

On wealth in [1, 100] the consumption rate is within 4e-5 of a, the share within 1e-3 of ω* (the
share is read on the savings grid), and J/x within 1e-3 of A. Risk aversion moves the share from
0.65 to 0.19 and the consumption rate only in the third decimal, as μ* alone carries it. The J/x
tolerance is the grid's: at relative risk aversion 5 the gap is 1.1e-3, 4.6e-4 and 1.7e-4 at 400,
800 and 1,600 nodes. The policy bends toward the grid's ends: c/x leaves the 5e-3 band below wealth
0.13 and above 630–700, the share leaves the 1e-3 band below 0.18–0.57 and above 140–270 on a
savings grid that ends at 803. The pushed mass is conserved and its mean wealth is the true law's,
Σ_s Λ(s)·s·E[ω(s)'r].

Relative to the paper:

- Returns are i.i.d. and two assets are built; the general stationary return process with the
  information variable z, and K > 2 assets, are not.
- μ is the Kreps–Porteus power mean; other mean value functionals, such as Chew–Dekel's, are not
  built.
- Section 6's representative agent, its Euler equations and asset prices are not built.

## Run

```bash
julia --project=. examples/epstein_zin/steady_state.jl
```

## References

- Epstein and Zin (1989), "Substitution, Risk Aversion, and the Temporal Behavior of Consumption and
  Asset Returns: A Theoretical Framework," *Econometrica* 57(4), 937–969. Section 5, (5.1)–(5.8) and
  Theorem 5.1.
