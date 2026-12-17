# Kreps and Porteus (1978), "Temporal Resolution of Uncertainty and Dynamic Choice Theory"

Only the decision side ships: the actions the individual takes in the paper's decision trees. The
problem has a finite horizon, so there is no steady state, and no Jacobians, which are taken around
one.

## Mechanism

The individual faces a dynamic choice problem with T = 1. At time 0 it chooses an action d0, a
lottery over a payoff z0 and the choice problem x1 it faces at time 1; at time 1 it chooses an
action d1 from x1, a lottery over the payoff z1. Theorem 1 represents its choices by

    U_{y1}(x1) = max_{d1 ∈ x1} E_{d1}[U(z0, z1)],    U_{y0}(z0, x1) = u0(z0, U_{y1}(x1)),

and d0 maximises E_{d0}[U_{y0}]. u0 is applied to the value of the time-1 problem before the time-0
expectation is taken, so when uncertainty resolves matters; by the paper's Theorem 3, with u0 convex
the individual prefers it resolved early, with u0 concave late, and with u0 affine it is indifferent.
Section 4's Figure 2 is a fair coin paying z1 = 0 or 10 with
z0 = 5, flipped at t = 1 under d0(a) and at t = 0 under d0(b).

## Chain

```julia
choose_0 ∘ draw_0 ∘ choose_1 ∘ draw_1
```

| Stage | Role |
|---|---|
| `ArgmaxStage(:d0)` | Chooses the time-0 action. |
| `MarkovStage(:node)` | Draws the pair (z0, x1) by d0's lottery. A node is a time-1 problem whose lotteries are unresolved; its z0 is the history y1. |
| `ArgmaxStage(:d1)` | Chooses an action of the node's x1; a reward of −Inf rules out actions x1 does not hold. |
| `MarkovStage(:z1)` | Draws z1 by d1's lottery. |

The block composes exported stages only. It is a semi-example in that the driver runs each stage's
`backward!` and `forward!` by hand and applies u0 between the two periods' passes, reading z0 off the
node, since a stage takes expectations of the value linearly. The stages are built apart for that
reason, and the driver reads the time-0 action off `persisted`.

## Results

```
Figure 1: U(z0, z1) = (z0 + z1)^½
  node 1 (z0 = 3): E_d1[U] 2.542, 2.482; U_y1 2.542; u0 = y²: U_y0 6.460
  node 2 (z0 = 4): E_d1[U] 2.694; U_y1 2.694; u0 = y²: U_y0 7.260
  node 3 (z0 = 3): E_d1[U] 2.389; U_y1 2.389; u0 = y²: U_y0 5.707
  node 4 (z0 = 3): E_d1[U] 2.694; U_y1 2.694; u0 = y²: U_y0 7.260
  node 5 (z0 = 4): E_d1[U] 2.694, 2.658; U_y1 2.694; u0 = y²: U_y0 7.260
  u0     E_d0(a)[U_y0]   E_d0(b)[U_y0]   taken   value     mass                node gap   z1 gap
  y²            6.8599          6.8716   b       6.8716   1.000000000000000   0.0e+00    0.0e+00
  y^½           1.6179          1.6175   a       1.6179   1.000000000000000   0.0e+00    0.0e+00
  y             2.6180          2.6180   a       2.6180   1.000000000000000   0.0e+00    0.0e+00
Figure 2: U(z0, z1) = (z0 + z1)^½
  node 1 (z0 = 5): E_d1[U] 3.055; U_y1 3.055; u0 = y²: U_y0 9.330
  node 2 (z0 = 5): E_d1[U] 2.236; U_y1 2.236; u0 = y²: U_y0 5.000
  node 3 (z0 = 5): E_d1[U] 3.873; U_y1 3.873; u0 = y²: U_y0 15.000
  u0     E_d0(a)[U_y0]   E_d0(b)[U_y0]   taken   value     mass                node gap   z1 gap
  y²            9.3301         10.0000   b       10.0000   1.000000000000000   0.0e+00    0.0e+00
  y^½           1.7477          1.7317   a       1.7477   1.000000000000000   0.0e+00    0.0e+00
  y             3.0545          3.0545   a       3.0545   1.000000000000000   0.0e+00    0.0e+00
```

Figure 1's nodes are x1(a) to x1(e) in order. Under u0 = y² the block gives the paper's
E_{d0(a)} = 6.86 and E_{d0(b)} = 6.87 and takes d0(b), and Figure 2's 9.33 against 10; under
u0 = y^½ Figure 2's 1.748 against 1.732. The figures' time-1 numbers differ from the block's in the
third decimal where the figures round before the next step (2.542² = 6.462, against 6.460 unrounded).
The paper gives no Figure 1 numbers under y^½. Under u0 = y, von Neumann–Morgenstern utility on
(z0, z1), the two actions are equal to the printed digits, as the paper says they must be in
Figure 2, and the first is taken. The gaps are the largest differences between the pushed mass and
each lottery reached, d0's over the nodes and the chosen d1's over z1.

Relative to the paper:

- Problems with T > 1, and u_t depending on the whole history, are not built; the block's
  `u0(z0, y)` reads z0 only.
- The temporal lotteries of Section 4 onward, the paper's equivalent form of the problem, are not built.

## Run

```bash
julia --project=. examples/kreps_porteus/steady_state.jl
```

## References

- Kreps and Porteus (1978), "Temporal Resolution of Uncertainty and Dynamic Choice Theory,"
  *Econometrica* 46(1), 185–200. Theorem 1, Figure 1 and Section 4's Figure 2.
