# Caplin, Dean and Leahy (2019), "Rational Inattention, Optimal Consideration Sets, and Stochastic Choice"

Only the decision side ships: the decision maker's choice probabilities. The paper's problem is one
decision, so there is no steady state, and no Jacobians, which are taken around one.

## Mechanism

A decision maker with a prior μ over finitely many states ω chooses one of the actions a, whose
payoffs u(a, ω) depend on the state. Before choosing it can learn about the state, at a cost of λ
times the mutual information between state and action: the Shannon cost of Matějka and McKay, not a
generalisation of it. The paper's Section 2 reduces the optimum to the unconditional probabilities
P(a). Given them, choice in each state is the logit

    P(a | ω) = P(a)·e^{u(a,ω)/λ} / Σ_b P(b)·e^{u(b,ω)/λ},                    (2)

and its Proposition 1 says P is optimal if and only if, for every action,

    Σ_ω μ(ω)·e^{u(a,ω)/λ} / Σ_b P(b)·e^{u(b,ω)/λ} ≤ 1,                       (3)

with equality where P(a) > 0. What the paper adds to Matějka and McKay is the second half: the
condition on the actions never chosen. The actions with P(a) > 0 are the consideration set, and
typically many actions lie outside it.

Consumer Problem 1, its Section 3.1, has one good alternative among M, the state being which, the
prior ordered μ₁ ≥ μ₂ ≥ … . Theorem 1 gives the optimum in closed form at δ = e^{(u_G−u_B)/λ} − 1:
the consideration set is the first K alternatives, K fixed by μ_K > Σ_{k≤K} μ_k/(K + δ) ≥ μ_{K+1},
each considered alternative is taken with probability (μᵢ(K + δ) − Σ_{k≤K} μ_k)/(δ·Σ_{k≤K} μ_k), and
the posterior that a chosen alternative is the good one is the same for all of them,
(1 + δ)·Σ_{k≤K} μ_k/(K + δ). Example 1 sets M = 10, u_G = 1, u_B = 0 and μ_k ∝ β^{k−1} with
β = 0.8.

## Chain

```julia
LogitChoiceStage(:action)        # ε = λ, cost −λ·log P(a), +Inf where P(a) = 0
```

| Stage | Role |
|---|---|
| `LogitChoiceStage(:action)` | From each state to the actions at scale λ, its cost −λ·log P(a) read from the environment. Backward, V(ω) = λ·log Σ_a P(a)·e^{u(a,ω)/λ}, the denominator of (2) and (3); forward, a state's mass goes to the actions by (2). |

An action outside the consideration set costs +Inf, so it gets no mass and the block's value and
push stay finite: the driver checks every entry of the pushed mass.

The block composes one exported stage. It is a semi-example in that the driver drives `backward!`
and `forward!` by hand, as `discrete_ri` reads its choice probabilities: P is found by the
Blahut–Arimoto step of the paper's Section 2.2, each pass solving the block at the current P and
setting P(a) to the mass the prior sends to a through `forward!`. Proposition 1's ratios (3) are
read off the block's own V. The iteration reaches its zeros only in the limit, each P(a) off the set
shrinking by its ratio per pass; once it has converged (no P(a) moving by 1e-13), the actions whose
ratio is below one are set to zero, as Proposition 1 requires of them, and the block is solved once
more there. Blahut–Arimoto starts from equal probabilities, any full-support start serving; that is
the iteration's start, not the default rule it converges to.

## Results

```
Consumer Problem 1 (Example 1): 10 alternatives, prior ∝ 0.8^(k−1), u_G = 1, u_B = 0
  λ = 1.0  (δ = 1.7183), 9278 Blahut–Arimoto passes
    consideration set {a₁, a₂, a₃}, Theorem 1 K = 3; largest |ΔP| from Theorem 1 7.0e-12
    P(a)              0.5434 0.3183 0.1383 0.0000 0.0000 0.0000 0.0000 0.0000 0.0000 0.0000
    Prop. 1 ratios    1.0000 1.0000 1.0000 0.9980 0.9586 0.9271 0.9018 0.8816 0.8655 0.8526
    posterior that a chosen alternative is good: 0.314964 to 0.314964; Theorem 1 0.314964
    mass 1.000000000000000, all finite: true
  λ = 0.5  (δ = 6.3891), 518 Blahut–Arimoto passes
    consideration set {a₁, a₂, a₃, a₄, a₅, a₆}, Theorem 1 K = 6; largest |ΔP| from Theorem 1 2.3e-12
    P(a)              0.3691 0.2640 0.1799 0.1126 0.0588 0.0157 0.0000 0.0000 0.0000 0.0000
    Prop. 1 ratios    1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 0.9490 0.8739 0.8139 0.7658
    posterior that a chosen alternative is good: 0.493007 to 0.493007; Theorem 1 0.493007
    mass 1.000000000000000, all finite: true
  λ = 0.4  (δ = 11.1825), 1050 Blahut–Arimoto passes
    consideration set {a₁, a₂, a₃, a₄, a₅, a₆, a₇}, Theorem 1 K = 7; largest |ΔP| from Theorem 1 3.8e-13
    P(a)              0.3221 0.2398 0.1739 0.1213 0.0791 0.0454 0.0184 0.0000 0.0000 0.0000
    Prop. 1 ratios    1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 0.9809 0.8759 0.7918
    posterior that a chosen alternative is good: 0.593194 to 0.593194; Theorem 1 0.593194
    mass 1.000000000000000, all finite: true
  λ = 0.2  (δ = 147.4132), 21 Blahut–Arimoto passes
    consideration set {a₁, a₂, a₃, a₄, a₅, a₆, a₇, a₈, a₉, a₁₀}, Theorem 1 K = 10; largest |ΔP| from Theorem 1 1.1e-14
    P(a)              0.2325 0.1846 0.1463 0.1157 0.0912 0.0716 0.0559 0.0434 0.0334 0.0253
    Prop. 1 ratios    1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000
    posterior that a chosen alternative is good: 0.942826 to 0.942826; Theorem 1 0.942826
    mass 1.000000000000000, all finite: true
Section 3.1.3: the set {a₁, a₃} at λ = 1.0
  Corollary 1's (10): 0.3902 > 0.2689
  P(a₁) = 0.7375, P(a₃) = 0.2625; Prop. 1 ratios a₁ 1.000000, a₃ 1.000000, a₂ 1.138189
Example 2: a₁ pays 5.5 for sure, a₂ … a₆ pay 10 or 0 on independent fair coins
  λ =   30: consideration set {a₁}                     P(a₁) 1.0000, P(each risky) 0.0000, ratios 1.0000 0.9972
  λ =   20: consideration set {a₁, a₂, a₃, a₄, a₅, a₆} P(a₁) 0.5110, P(each risky) 0.0978, ratios 1.0000 1.0000
  λ =    2: consideration set {a₂, a₃, a₄, a₅, a₆}     P(a₁) 0.0000, P(each risky) 0.2000, ratios 0.7290 1.0000
  λ =    1: consideration set {a₁, a₂, a₃, a₄, a₅, a₆} P(a₁) 0.0281, P(each risky) 0.1944, ratios 1.0000 1.0000
Example 3 (Table 1): a = (5, 5), b = (6, 0), c = (0, 15), two states equally likely, λ = 10.0
  E z: a 1.65, b 1.41, c 2.74; consideration set {b, c}
  P 0.0000 0.0354 0.9646; Prop. 1 ratios 0.990177 1.000000 1.000000
```

At each of Figure 1's four costs the block's consideration set is Theorem 1's K, its P(a) is
Theorem 1's to 7e-12 or closer, and the posterior is the same for every chosen alternative and
equal to Theorem 1's. Proposition 1's conditions hold on the block's own values: the ratio is one on
the consideration set and below one off it, falling with the prior. The figures are the paper's
Figure 1: at λ = 1, three alternatives considered, taken with probabilities 0.54, 0.32 and 0.14,
each chosen one good with probability 0.315, the text's "about 31%"; as λ falls the set grows to
six, seven and all ten, and the posterior rises to 0.49, 0.59 and 0.94.

Section 3.1.3 shows why the condition off the set matters. The set {a₁, a₃} meets Corollary 1's
condition (10), so Blahut–Arimoto started on it converges to a policy meeting (3) with equality on
a₁ and a₃; but a₂'s ratio is 1.14, above one, so the policy is not optimal. The text puts the left
side of (10) at about 0.32; from its own μ(ω₁) ≈ 0.22 and μ(ω₃) ≈ 0.14 it is 0.14/0.36 ≈ 0.39, as
the block prints, and above the right side, 0.27, either way.

Examples 2 and 3 run on the same block with their own states and payoffs. Example 2's consideration
sets are the text's at the four λ it names: the safe option alone at λ = 30, all options at 20, the risky ones
alone at 2, all again at 1. In Example 3 at λ = 10 b and c are considered and a is not, though a's
expected normalised utility at the prior, 1.65, is above b's, 1.41: b hedges c better. The E z
column is the paper's Table 1.

Relative to the paper:

- Figure 1 is reproduced as numbers, not drawn.
- Example 2 is run at the four λ its text names, not over the ranges of its Figures 2 and 3, and
  Section 3.2.2's variant with risk aversion, its Figure 4, is not built.
- Section 4, which partitions the priors by the consideration set they lead to, is not built.

## Run

```bash
julia --project=. examples/caplin_dean_leahy/steady_state.jl
```

## References

- Caplin, Dean and Leahy (2019), "Rational Inattention, Optimal Consideration Sets, and Stochastic
  Choice," *Review of Economic Studies* 86(3), 1061–1094. The published version was not available;
  the block follows the working paper of January 2018, its Sections 2 and 3.
- Matějka and McKay (2015), "Rational Inattention to Discrete Choices: A New Foundation for the
  Multinomial Logit Model," *American Economic Review* 105(1), 272–298.
