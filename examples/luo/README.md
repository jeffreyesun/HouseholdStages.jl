# Luo (2008), "Consumption Dynamics under Information Processing Constraints"

Only the decision side ships: the consumer's value and consumption policy. With βR = 1 the state
the consumer acts on has a unit root, so the block has no stationary distribution, and none is
claimed. Nor are Jacobians, which are taken around one.

## Mechanism

The paper's consumer (its Section 2) has the permanent-income hypothesis's preferences: quadratic
utility u(C) = C − C²/2, bliss at one, and βR = 1. Its state is permanent income S, wealth plus the
present value of expected income, which moves as S' = R(S − C) + Ȳ + ζ'. Under full information it
consumes the annuity value C = (R − 1)/R·S + Ȳ/R, and consumption is a random walk.

The consumer does not see S. It takes in news about S through a channel of capacity κ bits a
quarter (Sims 2003): its signal may lower the entropy of S' by at most κ. With linear-quadratic-
Gaussian assumptions the posterior is normal, N(Ŝ, Σ), and the signal is S' + ξ', its noise's
variance set by κ. In the filter's steady state the posterior variance is Σ = ω²/(2^{2κ} − R²), ω²
the variance of ζ, and the perceived state Ŝ follows the Kalman filter

    Ŝ' = (1 − θ)·E[S'] + θ·(S' + ξ'),     θ = 1 − 2^{−2κ}.

Certainty equivalence holds, so the consumer applies the full-information rule to its perceived
state, C = (R − 1)/R·Ŝ + Ȳ/R (the paper's equation 2.17). Because the filter moves Ŝ only part of
the way towards each signal, consumption responds to an income shock with delay, and the shock not
yet consumed earns interest meanwhile, so the long-run response ends above full information's.

The capacity κ is given, as in the paper. With one state the information constraint binds, and κ
alone fixes the signal; the consumer chooses nothing about its attention. That is what separates
this block from `rational_inattention`, whose household picks the noise in its next wealth at a cost
per nat, saves under βR < 1, and has no filter.

## Chain

```julia
consume ∘ learn
```

The chain runs over `perceived`, Ŝ, one pass a quarter.

| Stage | Role |
|---|---|
| `ConsumptionSavingsStage(:perceived)` | Consumes C out of Ŝ and carries Ŝ − C; discounts by β = 1/R. |
| `MarkovStage(:perceived)` | The carry earns R, income Ȳ arrives, and the quarter's signal moves Ŝ. |

The block composes exported stages only, and the driver solves it with
`solve_vfi_steady_state_given_env!`.

### The perceived state, and the truth on no axis

Given everything the consumer has seen, its state is Ŝ: the truth is N(Ŝ, Σ) with Σ a constant, and
its utility reads consumption alone. Ŝ is a Markov process of its own. Combining the budget with the
filter gives the filter's innovations representation, as in the paper's Appendix A:

    Ŝ' = R(Ŝ − C) + Ȳ + η',     η' = θ·(S' + ξ' − E[S']),

with η' white noise of variance Ψ − Σ = (2^{2κ} − 1)·Σ whatever the truth, Ψ = R²Σ + ω² the prior
variance of S'. `learn` draws Ŝ' from N(R·a + Ȳ, Ψ − Σ) given the carry a. Backward, that is the
consumer's own expectation of its next value, so the Bellman equation the block iterates is the
paper's equation 7.2.

The truth would be needed only to move mass under it, and the block moves none it claims. Unlike
Kamdar's consumer, whose loss is paid at the truth, this one's payoff never reads S, so the truth
has no axis.

### The grid's ends

The perceived state lives on 1001 nodes over [−29.2, 20.8], around mean income Ȳ = 0.8 and below
the bliss point's Ŝ = 21.0. The carry lives on its own grid, (Ŝ-grid − Ȳ)/R, so that R·a + Ȳ falls
on a node and the lowest Ŝ can still consume.

At either end a normal draw loses a tail. Renormalising it would move the mean inward, paying a
consumer near the bottom a drift it has not saved for: under βR = 1 that free drift draws the whole
grid's consumption up. So each column of `learn` is a normal of variance Ψ − Σ recentred, by
bisection, until its mean on the grid is R·a + Ȳ. Near an end the draw is then less dispersed than
the filter's, a small gain in value whose trace in the policy fades within about ten units of either
end. The driver checks on |Ŝ − Ȳ| ≤ 10.

## Results

```
Luo (2008): the inattentive permanent-income consumer, κ = 1.00 bits a quarter
  VFI iters = 2477 (full information 2477); no distribution: Ŝ has a unit root
  gain θ                                  : 0.7500
  posterior variance Σ                    : 0.02729
  signal noise variance                   : 0.03639
  innovation variance of Ŝ, Ψ − Σ         : 0.08188   (full information 0.08133)
  On |Ŝ − Ȳ| ≤ 10, 401 nodes                block      closed form
    policy slope ∂C/∂Ŝ                    0.009897   0.009901
    policy intercept                      0.792067   0.792079
    max |C − closed form|                 1.4e-04
    V at Ŝ = 0.80                          48.439470  48.439468
    max |V − closed form|                 2.9e-04
    |V − closed form| at Ŝ = 0.80          2.1e-06
    |V − closed form| at Ŝ = 10.80, 10 from the top end  2.9e-04
  Cost of inattention J(S) − Ĵ(S) at S = Ŝ = 0.80
    in utility                            2.7148e-04 2.7157e-04
    in dollars a quarter                  0.116      0.116   (paper's Table 2: 0.12)
  ΔC i quarters after a unit income shock, the block's slope times the filter's gain
    i = 0…4                               0.00742  0.00187  0.00047  0.00012  0.00003
    closed form θH₁[(1 − θ)R]^i            0.00743  0.00188  0.00047  0.00012  0.00003
    long-run response, block               0.00993   (full information H₁ = 0.00990)
  Cost of inattention by capacity, dollars a quarter (paper's Table 2, γ = 4)
     κ bits    block     closed form   paper
      0.3      0.6999    0.7001        0.69
      0.6      0.2716    0.2717        0.27
      1.0      0.1164    0.1164        0.12
      2.0      0.0232    0.0232        0.02
      3.0      0.0055    0.0055        0.01
```

The block's policy is the paper's: on the interior its slope is (R − 1)/R to 0.04% and consumption is
within 1.4·10⁻⁴ of the closed form, about 0.02% of its level. Its value is the paper's quadratic
B₀ + B₁Ŝ + B₂Ŝ² to 2.1·10⁻⁶ at mean income, in a value near 48. The gap grows towards the grid's
ends, to 2.9·10⁻⁴ at the band's edge, 10 from the top end: it is the recentred draws near the ends,
less dispersed than the filter's, showing through.

The cost of inattention is the paper's welfare measure (its Section 4): the full-information value
less the inattentive one at the same point, J(S) − Ĵ(S) = (R² − 1)·Σ/2R. The driver solves the block
twice, at κ and at κ = ∞, where θ = 1 and Ŝ = S, and differences the two values. The two solves'
innovation variances are close, 0.08188 and 0.08133, so the grid's ends move both values almost
equally, and the difference matches the closed form to 0.03%. Annuitised and over the marginal
utility at mean income, it is 12 cents a quarter at κ = 1 bit, and the table agrees with every entry
of the paper's Table 2 at local risk aversion 4 to the paper's last digit, except 0.69 at κ = 0.3,
where the block gives 0.6999 and the closed form 0.7001; the paper's own columns at risk aversion 1
and 10, 0.174 and 1.74, put that entry at 0.70. The cost is small because the inattentive consumer's
mistakes are mean zero and its value is quadratic: it loses only the variance its noisy estimate
adds.

The last rows are what the policy implies for consumption's response to a unit shock ζ: the block's
slope times the filter's response of Ŝ, θ[(1 − θ)R]^i. Three-quarters of the response comes on
impact at κ = 1 bit and the rest over the following year. The total ends 0.3% above full information's,
because the shock not yet consumed earned interest. These rows test only the block's policy slope:
θ and (1 − θ)R are the filter's, in closed form.

Relative to the paper:

- The state is the paper's single combined state S (its equation 2.14), with the permanent
  aggregate and transitory idiosyncratic income innovations consolidated into ζ, as in its welfare
  calculation. The aggregation over consumers (Sections 2.2.2 and 3) and the AR(1) income growth of
  its calibration lie outside the block.
- Σ is the filter's steady state, as in the paper; the transition from a prior Σ₀ is not built.
- Units are the paper's, bliss at one. Ȳ = 0.8 gives local risk aversion Ȳ/(1 − Ȳ) = 4, and ω is
  Pischke's (1995) income standard deviation, $2,470 on a mean of $6,929, in those units.

## Run

```bash
julia --project=. examples/luo/steady_state.jl
```

## References

- Luo (2008), "Consumption Dynamics under Information Processing Constraints," *Review of Economic
  Dynamics* 11(2), 366–385. The published version was not available; the block follows the working
  paper, University of Hong Kong, May 2006.
- Sims (2003), "Implications of Rational Inattention," *Journal of Monetary Economics* 50(3), 665–690.
- Pischke (1995), "Individual Income, Incomplete Information, and Aggregate Consumption,"
  *Econometrica* 63(4), 805–840.
