# Klibanoff, Marinacci and Mukerji (2005), "A Smooth Model of Decision Making under Ambiguity"

Only the decision side ships: the investor's chosen allocation. The paper's problem is static, so
there is no steady state, and no Jacobians, which are taken around one. Nor is a distribution
claimed: the logit's forward pass weights the two models by their tilted weights, not by the
investor's belief μ (see below).

## Mechanism

The paper's Section 7 splits one dollar between two assets. The state ω is ω₁ or ω₂, and the
investor does not know its law. It holds a second-order belief μ over two models of it, probability
½ each on π₀, with π₀(ω₁) = ¼, and π₁, with π₁(ω₁) = ¾. The smooth model ranks an allocation by

    E_μ φ(E_π u(wealth)),     u(w) = −e^{−a·w},  φ(v) = −e^{−α·v}:

u is CARA within a model, and φ, concave across models, adds constant ambiguity aversion α. At
α = 0 the investor averages the models by μ and is an expected-utility maximiser.

The assets are the paper's Table 1, gross payoffs per dollar. f, the ambiguous asset, pays 2 in ω₁
and 1 in ω₂, so its return depends on which model is true. l, risky but unambiguous, pays 3 or 1 on
a fair coin independent of ω. δ, the safe asset, pays 1.15. Example 4 splits the dollar between δ and
f (the paper's Table 2), Example 5 between l and f (its Table 3), both at a = 2. In Example 4
ambiguity aversion and risk aversion both push the dollar towards δ; in Example 5 risk aversion
pushes it towards f, a diversifier against l, and ambiguity aversion pushes it back towards l.

With φ exponential the certainty equivalent across models is

    φ⁻¹(E_μ φ(v)) = −(1/α)·log Σ_m μ_m·e^{−α·v_m},

the log-sum-exp of a logit at negative scale. `LogitChoiceStage` with ε = −1/α and cost
C_m = −ε·log μ_m computes ε·log Σ_m e^{(v_m − C_m)/ε}, which is that number; `hansen_sargent` uses
the same stage this way over income. Being a monotone transform of E_μ φ(·), it ranks allocations
as the smooth model does.

## Chain

```julia
allocate ∘ doubt ∘ draw            # Example 4
allocate ∘ doubt ∘ draw ∘ toss     # Example 5
```

One pass is the static problem, in time order.

| Stage | Role |
|---|---|
| `ArgmaxStage(:x)` | Chooses the amount x in the first asset (δ or l); the rest goes in f. |
| `LogitChoiceStage(:model)` | The second-order belief: ε = −1/α, C = −ε·log μ. At α = 0, a `MarkovStage(:model)` with weights μ. |
| `MarkovStage(:omega)` | Draws ω from the model's π. |
| `MarkovStage(:coin)` | Example 5 only: the fair coin that pays l. |

The block composes exported stages only. It is a semi-example in one respect: the driver runs one
`backward!` by hand from the terminal utility u(wealth) on each end cell, as `cara_normal` does,
since the problem is a single pass against a terminal value rather than a fixed point. It reads the
chosen x as a policy off `ArgmaxStage`, and pushes a unit mass through `forward!` to check it.

### What the forward pass weights

Backward, the logit computes the certainty equivalent above. Forward, it sends mass to each model
in proportion to μ_m·e^{−α·v_m}, which is μ_m·φ′(v_m) normalised: the weights that make the smooth
model's first-order condition an expected-utility one. They tilt towards the model worse for the
chosen portfolio, here π₀, under which f's good state ω₁ is unlikely. They are not the investor's
belief μ, so the mass leaving the block is not a distribution of outcomes, and the driver reads none
off it beyond checking that it sums to one.

## Results

```
Table 2 (Example 4): amount in the safe asset δ, the rest in the ambiguous f
  a = 2, μ = ½ on π₀(ω₁) = ¼ and π₁(ω₁) = ¾, allocation step 1e-05
       α     block      paper       |Δ|       mass    weight on π₀
    0.00   0.132700   0.1327      0.0e+00   1.000000   0.5000
    0.02   0.132970   0.132973    3.0e-06   1.000000   0.5003
    2.00   0.158940   0.158941    1.0e-06   1.000000   0.5262
   20.00   0.344940   0.344943    3.0e-06   1.000000   0.7091
  100.00   0.620080   0.620079    1.0e-06   1.000000   0.9521
  200.00   0.675270   0.675267    3.0e-06   1.000000   0.9949
Table 3 (Example 5): amount in the risky asset l, the rest in the ambiguous f
  a = 2, μ = ½ on π₀(ω₁) = ¼ and π₁(ω₁) = ¾, allocation step 1e-05
       α     block      paper       |Δ|       mass    weight on π₀
    0.00   0.475770   0.47577     0.0e+00   1.000000   0.5000
    0.02   0.475810   0.475807    3.0e-06   1.000000   0.5001
    2.00   0.479520   0.479518    2.0e-06   1.000000   0.5125
   20.00   0.511140   0.511136    4.0e-06   1.000000   0.6170
  100.00   0.599730   0.599734    4.0e-06   1.000000   0.8842
  200.00   0.635790   0.635793    3.0e-06   1.000000   0.9776
```

Every entry of both tables is the paper's to within the allocation grid's step of 1e-05: the largest
gap is 4.0e-06, and the α = 0 rows, which the paper gives to four and five digits, agree to those
digits. The comparative statics are the paper's. In Example 4 the safe holding rises with α, from
0.132700 to 0.675270, ambiguity aversion reinforcing risk aversion. In Example 5 the holding of l rises
with α, from 0.475770 to 0.635790: f is a worse diversifier the more the investor fears the model under
which it pays badly. The weight the forward pass lands on π₀ rises with α in both, from μ = ½ at
α = 0 towards one, and the unit mass pushed through is conserved in every row.

Relative to the paper:

- Its Table 4, which varies a at ambiguity neutrality, α = 0, where the investor maximises expected
  utility, is left out by choice. Its rows at a = 0.02 and 20 are the same block at other a, the
  first on a grid reaching past 21.2; at a = 100 and 200 the part of expected utility the allocation
  moves falls below double precision, so the block cannot find them; its a = 0 row, with linear u,
  has no finite optimum. Its a = 2 entry is Table 3's α = 0 row.
- Only Section 7's φ, exponential and linear at α = 0, is built, not the general concave φ of the
  representation: the exponential makes the average over models one exported stage.
- u is CARA with a > 0 as written; the paper's linear u at a = 0 is not.
- The allocation grid runs from −0.5 to 1.5, past [0, 1], since the paper does not rule out a short
  position; every optimum here is interior to it.

## Run

```bash
julia --project=. examples/klibanoff_marinacci_mukerji/steady_state.jl
```

## References

- Klibanoff, Marinacci and Mukerji (2005), "A Smooth Model of Decision Making under Ambiguity,"
  *Econometrica* 73(6), 1849–1892. The published version was not available; the block follows the
  working paper of April 2003, its Section 7 and Tables 1–3.
