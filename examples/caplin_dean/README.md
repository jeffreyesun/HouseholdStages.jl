# Caplin and Dean (2015), "Revealed Preference, Rational Inattention, and Costly Information Acquisition"

Only the decision side ships: the strategy and actions the decision maker takes. The paper's problem
is one decision, so there is no steady state, and no Jacobians, which are taken around one.

## Mechanism

A decision maker with a prior μ over states ω faces a decision problem A, actions a with payoffs
u(a, ω). It chooses an attention strategy π, a law of signals in each state, then an action at the
posterior each signal leads to. Its gross value is

    G(A, π) = Σ_γ P(γ)·max_a Σ_ω γ(ω)·u(a, ω),

P(γ) the signal's marginal and γ(ω) the posterior, and it chooses π to maximise G(A, π) − K(π). The
attention cost K is any function of the whole strategy, +∞ off the strategies it may take; the
paper's results are tests of state-dependent choice data P(a | ω) against every such K. Its
Theorem 1: data have a costly-information representation if and only if they satisfy NIAS (each
chosen action is optimal at its revealed posterior) and NIAC (no reassignment of the revealed
strategies across problems raises total gross value). The proof builds K from the data: finite on
the revealed strategies, priced so that each problem's own strategy is optimal, +∞ elsewhere.

## Chain

```julia
attend ∘ perceive ∘ act ∘ resolve
```

| Stage | Role |
|---|---|
| `ArgmaxStage(:strategy)` | Chooses π from a finite set, its reward −K(π), K read from the environment; +Inf rules a strategy out. |
| `MarkovStage(:signal)` | Draws the signal from its marginal under π. |
| `ArgmaxStage(:action)` | Chooses the action at each (strategy, signal), so at each posterior. The state is not yet an axis, so the action cannot read it. |
| `MarkovStage(:state)` | Draws the state from the posterior. |

Drawing the signal first and the state from the posterior gives the paper's joint law of state,
signal and action. Backward from u(a, ω), the state's draw takes each action's expected utility at
the posterior, the action's choice its maximum, the signal's draw the average, G(A, π), and the
strategy's choice the maximum of G − K. The ArgmaxStages take the first of tied maxima.

The block composes exported stages only. It is a semi-example in that the driver drives `backward!`
from u(a, ω) and `forward!` from a unit mass by hand, as `klibanoff_marinacci_mukerji` does, the
problem being one pass against a terminal payoff; G(A, π) is the block's value with π the only
strategy allowed, and P(a | ω) is read off the pushed mass.

## Results

```
Appendix 2 (No Strong Blackwell): a = (10, 0), b = (0, 10), c = (7.5, 7.5), two states equally likely
  G(A, π*) = 7.5000, G(A, I) = 7.5000
  π*'s signal 1, posterior (0.75, 0.25): expected utility of a, b, c 7.50 2.50 7.50
  π*'s signal 2, posterior (0.25, 0.75): expected utility of a, b, c 2.50 7.50 7.50
  K(π*)   taken   actions   value    q(a|ω₁)  q(b|ω₂)  q(c|ω₁)  mass
   0.00   π*      a, b      7.5000   0.7500   0.7500   0.0000   1.000000000000000
   0.01   I       c         7.5000   0.0000   0.0000   1.0000   1.000000000000000
   1.00   I       c         7.5000   0.0000   0.0000   1.0000   1.000000000000000
Theorem 1 on Experiment 3's problems 9 to 12: a = (23, 23), b = (20, 25), c = (30, 10), (35, 5), (40, 0)
  data: problem 9 chooses a; problems 10 to 12 choose c on ω₁'s signal and b on ω₂'s, right with probability 0.7, 0.8, 0.9
  G(A_j, π) for the strategies I, π0.7, π0.8, π0.9, full, π0.6
    problem  9: 23.0000 23.2500 23.5000 23.7500 24.0000 23.0000
    problem 10: 23.0000 23.7500 25.0000 26.2500 27.5000 23.0000
    problem 11: 23.0000 24.7500 26.5000 28.2500 30.0000 23.0000
    problem 12: 23.0000 25.7500 28.0000 30.2500 32.5000 23.5000
  K: 0.0000 0.2500 1.5000 3.2500 Inf Inf
  problem   G − K                                              optimal set   taken   value    max|Δq|   mass
   9        23.0000 23.0000 22.0000 20.5000 -Inf -Inf          I, π0.7       I       23.0000   0.0e+00   1.000000000000000
  10        23.0000 23.5000 23.5000 23.0000 -Inf -Inf          π0.7, π0.8    π0.7    23.5000   0.0e+00   1.000000000000000
  11        23.0000 24.5000 25.0000 25.0000 -Inf -Inf          π0.8, π0.9    π0.8    25.0000   0.0e+00   1.000000000000000
  12        23.0000 25.5000 26.5000 27.0000 -Inf -Inf          π0.9          π0.9    27.0000   0.0e+00   1.000000000000000
```

Appendix 2 is the paper's: π* is right with probability ¾ and I is uninformative, both gross 7.5, and
at π*'s posteriors a ties c and b ties c. At K(π*) = K(I) = 0 the block takes π*, a on the first
signal and b on the second, the data's P(a | ω₁) = P(b | ω₂) = ¾; the ties fall to the data's
choices, as the draft's Definition 4, which allows mixed choice among optimal actions, permits. A cost
of π* above I's, 0.01 or 1 here, turns the choice to I and c: the gross values are equal, so no K
with π* strictly dearer than I, as a strictly monotone K would make it, represents the data.

Theorem 1 runs on a data set stated here, not the experiment's: problem 9 inattentive, problems 10
to 12 attentive, more accurate as c's stakes grow. The revealed strategies are read off the data by
the draft's Definitions 6 and 7, the prices K are the longest paths in the steps
G(A_j, π_l) − G(A_j, π_j) from I, one solution of the inequalities the proof's prices satisfy, and
two strategies outside the data, full information and π0.6, cost +∞. In every problem the data's
strategy is in the optimal set, and the block, the data's strategy listed first so that ties fall
to it, reproduces the data's P(a | ω) exactly. K rises with accuracy, and by increasing steps.

Relative to the paper:

- The experiments and their data are not built.
- The strategy set is finite; costs on a continuum of strategies are not built.
- Theorem 2 (costs that are monotone, mixture-feasible and normalised) and the sequential model of
  Section 4 are not built.

## Run

```bash
julia --project=. examples/caplin_dean/steady_state.jl
```

## References

- Caplin and Dean (2015), "Revealed Preference, Rational Inattention, and Costly Information
  Acquisition," *American Economic Review* 105(7), 2183–2203. The published article was not
  available; the block follows its online appendix (Appendix 2 and the proof of Theorem 1) and the
  preliminary draft of December 2013 (Definitions 4, 6 and 7, and Experiment 3's Table 3).
