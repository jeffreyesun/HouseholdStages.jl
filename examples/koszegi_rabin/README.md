# Kőszegi and Rabin (2009), "Reference-Dependent Consumption Plans"

Only the decision side ships: Section IV's two-period consumer in personal equilibrium. The problem
has two periods, so there is no steady state, and no Jacobians are claimed.

## Mechanism

The consumer splits wealth W between two periods, c1 + c2 = W, with m = log. W is known in advance,
or drawn from F and learned in period 1. In period 1 it feels gain-loss on its news: c1 against the
distribution of c1 its plan led it to expect, and, weighted by γ, its new c2 against the expected
distribution of c2, each through μ(x) = η·x for gains and η·λ·x for losses (A3′). The reference
point is the plan's own distributions. A personal equilibrium is a plan the consumer follows at every
W against the expectations it induces; the preferred one has the highest expected utility E[U_1]
among them (Definition 1).

## Chain

```julia
split      # then, by hand, the plan moves halfway to the best response
```

| Stage | Role |
|---|---|
| `ArgmaxStage(:wealth)` | From W to c2 on a grid of step 0.001, c1 = W − c2; the reward reads the plan's expected utilities from `env`, V_end = m(c2). |

The block is one exported stage. It is a semi-example in that the driver runs `backward!` by hand
inside the loop that makes the plan its own best response, and pushes the distribution of W through
`forward!`. A personal equilibrium sits on the kinks gain-loss has at the plan's own levels, so the
choice is over nodes, and W's nodes are whole steps of the c2 grid apart. A `ContinuousArgmaxStage`
places its policy at a parabola's vertex, which misses a kinked maximum: on a 2,001-node grid, from
(5, 5) at γ = 0.5, itself a personal equilibrium, its policy moved c1 off 5, and the loop drifted
upward without settling.

## Results

`steady_state.jl` runs in about 25 seconds.

```
η = 1.0, λ = 3.0, γ = 0.20 (1/λ = 0.333); c2 grid step 0.001
  W = 10 known: personal equilibria, best first; Proposition 5's c1 = 5.5556
    from c1 = 0.3·W             c1 5.5560–5.5560   c1 − c2 1.1120–1.1120   E[U_1] 3.206433
    from the even split         c1 5.5560–5.5560   c1 − c2 1.1120–1.1120   E[U_1] 3.206433
    from c1 = 0.6·W             c1 6.0000–6.0000   c1 − c2 2.0000–2.0000   E[U_1] 3.178054
    from c1 = 0.8·W             c1 7.6920–7.6920   c1 − c2 5.3840–5.3840   E[U_1] 2.876562
  W uniform on 81 nodes of [8, 12]: personal equilibria, best first
    from the even split         c1 5.7040–7.4880   c1 − c2 2.9760–3.6180   E[U_1] 2.930194
    from c2 = 3 at every W      c1 5.7040–7.5340   c1 − c2 3.0680–3.6660   E[U_1] 2.926065
    from c1 = 0.7·W             c1 5.7040–7.5340   c1 − c2 3.0680–3.6660   E[U_1] 2.925586
  preferred: c1 increasing in W true; condition (8)'s relative residual at most 8.40e-03
  forward!: mass 1.000000000000000, mean c2 3.264025, planned 3.264025
η = 1.0, λ = 3.0, γ = 0.50 (1/λ = 0.333); c2 grid step 0.001
  W = 10 known: personal equilibria, best first; Proposition 5's c1 = 5.0000
    from the even split         c1 5.0000–5.0000   c1 − c2 0.0000–0.0000   E[U_1] 3.218876
    from c1 = 0.3·W             c1 4.4440–4.4440   c1 − c2 -1.1120–-1.1120   E[U_1] 3.206433
    from c1 = 0.6·W             c1 6.0000–6.0000   c1 − c2 2.0000–2.0000   E[U_1] 3.178054
    from c1 = 0.8·W             c1 7.2730–7.2730   c1 − c2 4.5460–4.5460   E[U_1] 2.987371
  W uniform on 81 nodes of [8, 12]: personal equilibria, best first
    from the even split         c1 4.9110–6.8330   c1 − c2 1.6660–1.9660   E[U_1] 2.969044
    from c2 = 3 at every W      c1 4.9320–6.8930   c1 − c2 1.7860–2.0360   E[U_1] 2.965559
    from c1 = 0.7·W             c1 4.9320–6.8930   c1 − c2 1.7860–2.0360   E[U_1] 2.965559
  preferred: c1 increasing in W true; condition (8)'s relative residual at most 1.03e-02
  forward!: mass 1.000000000000000, mean c2 4.053728, planned 4.053728
```

With W known, the personal equilibria form an interval of c1, and a start inside it is already one.
Starts below it end at its bottom, starts above at its top: c1 from 5.556 to 7.692 at γ = 0.2, from
4.444 to 7.273 at γ = 0.5. Consumption utility falls as c1 moves from W/2, and gain-loss is zero on a
known plan, so the preferred equilibrium is the one nearest the even split. That is Proposition 5:
(W/2, W/2) when γ ≥ 1/λ, and equation (7)'s c1 = 5.5556 when γ < 1/λ, to the grid step.

With W uniform, every equilibrium found has c1 > c2 at every W, also at γ = 0.5, where a known W
gives the even split; that is Proposition 6. Condition (8) holds to within what one atom of F
leaves open: the plan's own level is a kink of mass 1/81, so a range of c1 is consistent at each W,
and at γ = 0.2 the rival equilibria differ by up to 0.046 in c1. With 41, 81 and 161 nodes of W, the residual of (8) is 1.6%, 0.84% and 0.42% at
γ = 0.2 and the rivals' largest gap 0.091, 0.046 and 0.023: both halve as F is refined. The
preferred plan is the best of those found from the starts listed. The pushed mass is conserved and
lands on the plan's c2.

Relative to the paper:

- μ is piecewise linear (A3′) and m is log; the paper's general μ and m are not built.
- Proposition 7's surprise wealth, Proposition 8 and uncertainty resolved in period 2 are not built,
  and Proposition 6's claim that lowering c1 raises E[U_1] is not checked.
- No search over all plans is made; the preferred equilibrium is ranked among the starts' only.

## Run

```bash
julia --project=. examples/koszegi_rabin/steady_state.jl
```

## References

- Kőszegi and Rabin (2009), "Reference-Dependent Consumption Plans," *American Economic Review*
  99(3), 909–936. Section I's model and Definition 1, Section IV, Propositions 5 and 6, equation (7)
  and condition (8).
