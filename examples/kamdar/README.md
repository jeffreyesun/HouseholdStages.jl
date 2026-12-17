# Kamdar (2019), "The Inattentive Consumer: Sentiment and Expectations"

## Mechanism

Two aggregate fundamentals drive the consumer's real wage: labor-market slackness θ, which lowers
the wage it is paid per unit of labor, and the price level p. Both are independent AR(1)s, and the
consumer sees neither. Each quarter it receives a costly signal, commits its labor supply, and
consumes what its earnings buy, so the budget holds at the true θ and p. Under full information it
would supply l* = ω(θ + p); without it, it supplies its expectation of l* and loses (l* − l)², the
paper's quadratic approximation of utility.

The consumer chooses its signal once, as in the paper's dynamic model (its Section 5): one signal
S = θ + h·p + ε each quarter, the form Maćkowiak, Matějka and Wiederholt (2018) show is optimal
here, with a weight h and a noise variance σ²_ε. It pays λ for each bit of information flow,
½·log₂(1 + h'Σ₁h/σ²_ε), Σ₁ the one-step-ahead variance of the fundamentals; the paper prints it
without the "1 +", which has no interior optimum, and this is Maćkowiak, Matějka and Wiederholt's
Lemma 2 form, which reproduces the paper's weight. It chooses the signal
that minimises its expected loss plus that cost. The consumer cares only about l*, so it buys one
signal on a combination of the two fundamentals rather than two signals. A high signal could be
slack or high prices, and the consumer raises its belief about both. Its beliefs about slackness and
prices then move together though the fundamentals are independent: the paper's sentiment, under
which a consumer expecting a slack labor market also expects high prices.

The fundamentals are aggregate, so the block's distribution is the joint law of the truth and one
consumer's beliefs at a random date. The cross-section at one date given the aggregate history, and
the paper's impulse responses to a shock to θ or p, are the caller's.

## Chain

```julia
learn ∘ work ∘ draw_slack ∘ draw_price ∘ loss ∘ discount
```

The chain runs over `(belief, labor, slack, price)`, one pass a quarter. `belief` indexes the
consumer's posterior mean x̂ = (θ̂, p̂), and `slack` and `price` are the true θ and p.

| Stage | Role |
|---|---|
| `MarkovStage(:belief)` | The quarter's signal moves the posterior mean, x̂ₜ = A·x̂ₜ₋₁ + K·vₜ. |
| `ArgmaxStage(:labor)` | The consumer supplies any labor, at no cost, on a grid of 31 nodes. |
| `MarkovStage(:slack)` | Nature draws θ from the consumer's posterior given x̂. |
| `MarkovStage(:price)` | Nature draws p from the posterior given x̂ and θ. |
| `UtilityStage` | The loss −(ω(θ + p) − labor)². |
| `TimeDiscountingStage` | β = 0. |

The block composes exported stages only. The signal is an input to it, and `steady_state.jl`
chooses the signal over block solves, the way an equilibrium loop finds a price.

### Labor under beliefs, mass under the truth

Given its signals, the consumer's posterior is Gaussian, N(x̂, Σ), with Σ the steady-state Kalman
filter's posterior variance. x̂ is a Markov process of its own. It moves by the filter's gain K
times the signal's innovation v, which is white noise of known variance whatever the truth: the
filter's innovations representation. So the block carries x̂ on one axis, moved by the
`MarkovStage` on `:belief`, and the true θ and p on two more.

After labor is chosen, a `MarkovStage` on each of `:slack` and `:price` draws the truth from the
consumer's posterior given x̂, θ first and then p given θ. Given everything the consumer has seen,
the fundamentals are distributed as its posterior, so these draws give the truth its law,
discretised on the θ and p grids. Every column of the draws is that discretised posterior given the
chosen signal, and its gain and Σ are built from that signal.

- **Backward**, the draws take the expectation of V under the posterior. The value reaching the
  labor choice depends only on x̂, so the consumer supplies E[l* | its signals] = ω(θ̂ + p̂).
- **Forward**, the draws are nature's. Mass moves under the truth, and the loss is paid at it.

Unlike Mankiw and Reis, the block carries no truth from one quarter to the next, so there is no
stale truth for a redraw to overwrite, and none to check. The check is instead Bayes consistency:
averaged over the beliefs, the posteriors must give the fundamentals their own law, variances
1/(1 − φ²) and no correlation. The driver compares both with the block's distribution. That the
truth is not carried also means the block cannot follow a surprise to θ or p through time: the block
is for the steady state.

### The signal's choice

Each candidate signal (h, σ²_ε) gives a gain, a posterior variance and a belief grid, and is one
stationary solve of the block. The block's distribution gives the expected squared labor error, and
the signal's bits are a closed form. `steady_state.jl` minimises their sum by golden-section search
on log σ²_ε and on h in turn, twice over. The same search on the closed form of the expected error,
the posterior variance of l*, ω²·1'Σ1, is the benchmark.

No choice in the block looks past the quarter: the signal is chosen once, and labor is static. The
paper's objective is accordingly proportional to one quarter's loss plus cost, and the block sets
β = 0, so value iteration settles in two sweeps.

## Results

```
Kamdar (2019): the inattentive consumer, λ = 1.0 a bit
  VFI iters = 2, Λ iters = 58
  ΣΛ (the consumers)                        : 1.000000000000
  signal weight on p, h                     : 1.033   (closed form 1.039)
  signal noise variance σ²_ε                : 1.977   (closed form 1.977)
  bits a quarter                            : 0.6308  (closed form 0.6332)
  expected squared labor error              : 0.5470  (ω²·1'Σ1 0.5450)
  mean beliefs θ̂, p̂                          : +2.1e-15, +4.2e-15

  The truth and the beliefs                  block      closed form
    var θ                                   2.0672     2.0459
    var p                                   2.9910     2.9496
    corr(θ, p)                              +0.0026    +0.0000
    var θ̂                                   0.6349     0.6082
    var p̂                                   1.4944     1.4494
    corr(θ̂, p̂)                              +0.9429    +0.9722
    slope of θ̂ on θ                         0.3065     0.2973
    slope of θ̂ on p                         0.3071     0.3095
    slope of p̂ on θ                         0.4434     0.4461
    slope of p̂ on p                         0.4996     0.4914

  By the cost of a bit λ, each signal chosen on the block (closed form in parentheses)
     λ     σ²_ε             h               bits             corr(θ̂, p̂)       slope of θ̂ on p
    0.5   0.882 (0.862)    1.022 (1.022)    0.957 (0.968)    0.943 (0.972)    0.346 (0.351)
    1.0   1.977 (1.977)    1.033 (1.039)    0.631 (0.633)    0.943 (0.972)    0.307 (0.309)
    2.0   4.932 (5.003)    1.050 (1.063)    0.369 (0.369)    0.943 (0.972)    0.246 (0.246)
```

Mass is one. The consumer's choice of signal on the block matches the closed form: at λ = 1 its noise
variance within the search's tolerance, about 2%, and its weight on the price level to within
0.006, where the objective is flat. That weight is the paper's: 1.04 at λ = 1, a little more
weight on the more persistent fundamental. The block's expected squared labor error is the closed
form's to 0.4%.

Bayes consistency holds to the grid. Averaged over the beliefs, the posteriors give the fundamentals
variances within 1.5% of 1/(1 − φ²) and a correlation of 0.003. The gap comes from the belief grid:
splitting each landing of the posterior mean between its neighbouring nodes adds a little variance
each quarter, so the beliefs are 3 to 4% more dispersed than the filter's and the truth drawn around
them inherits some of it. It also blurs the beliefs across the narrow axis of their distribution,
which lowers their correlation from 0.972 to 0.943.

The beliefs are the paper's sentiment. The fundamentals are independent, yet the beliefs about them
are correlated at 0.94: a consumer that believes the labor market is slack also believes prices are
high. The slopes say why. The slackness belief loads on the true price level as much as on slackness
itself, 0.31 on each, because the one signal cannot tell them apart. The consumer under-reacts to
both, each slope well below one.

The last table is the paper's comparative static in the cost of information. Cheaper bits buy a less
noisy signal and more of them, and the slackness belief responds more to the price level: 0.25 at
λ = 2, 0.35 at λ = 0.5. As information gets cheaper, the consumer's belief about slackness moves
further from the truth after a move in prices, as in the paper's Figure 8 (of the December 2019
draft): it learns more precisely only the combination it cares about. The beliefs' correlation is
the same at every λ, in the closed form as in the block.

Relative to the paper:

- The block is the paper's dynamic model (its Section 5). The static model and the two-period model
  with saving (Sections 3 and 4) are not built.
- The signal takes the paper's form, one signal on current slackness and prices, and the bits are the
  information flow of Maćkowiak, Matějka and Wiederholt (2018, Lemma 2), which the paper cites. With
  it the search returns the paper's h = 1.04 at λ = 1.
- The block's distribution is the joint law of the aggregate state and one consumer's beliefs at a
  random date. The cross-section at one date, where all consumers face the same θ and p, and the
  paper's impulse responses are the caller's.
- Beliefs sit on 5 × 31 nodes along the principal axes of their distribution, θ and p on 17 nodes
  each, and labor on 31.

## Run

```bash
julia --project=. examples/kamdar/steady_state.jl
```

## References

- Kamdar (2019), "The Inattentive Consumer: Sentiment and Expectations," job market paper,
  University of California, Berkeley; December 2019 draft (AEA 2020).
- Maćkowiak, Matějka and Wiederholt (2018), "Dynamic Rational Inattention: Analytical Results,"
  *Journal of Economic Theory* 176, 650–692.
- Arcidiacono (2004), "Ability Sorting and the Returns to College Major," *Journal of Econometrics*
  121(1–2), 343–375, for the draw of the hidden state from the posterior.
