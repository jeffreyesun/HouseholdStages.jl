# Galichon and Salanié (2022), "Cupid's Invisible Hand: Social Surplus and Identification in Matching Models"

## Mechanism

Men of type x and women of type y match in a frictionless market with transferable utility. A
couple produces a joint surplus `Φ[x, y]`, and an equilibrium transfer splits it into the man's
systematic utility `U[x, y]` and the woman's `Φ[x, y] − U[x, y]`. Each man chooses a partner type
or to stay single, maximising `U[x, y]` plus a type-I extreme-value taste of scale `σ_m`; each woman
does the same with her own scale `σ_w`. This separable logit is the paper's leading case, Choo and
Siow's model with a scale on each side. A side's expected utility is
`Gₓ(U) = σ_m·log(1 + Σ_y exp(U[x, y]/σ_m))`, and the paper's result is that the equilibrium
minimises the dual of the social surplus, `Σₓ nₓ Gₓ(U) + Σ_y m_y H_y(Φ − U)`, whose gradient is the
excess of men's demand for each kind of match over women's.

The block is one side's problem; the same builder serves both, a woman's utilities passed as the
transpose of `Φ − U`. The transfers are the equilibrium and the caller's: `steady_state.jl` descends
the dual by a Newton step on each pair's log excess demand until the two sides demand the same
matches. Separable heterogeneity other than the logit, which the paper also allows, is not built:
`LogitChoiceStage` prices choice by entropy only.

## Chain

```julia
draw_type ∘ choose ∘ no_future
```

over `(own, partner)`, partner 0 being single; three types a side.

| Stage | Role |
|---|---|
| `MarkovStage` (`:own`) | A fresh agent's type, drawn from the side's type distribution. |
| `LogitUtilityStage` (`:partner`) | The logit over single and the other side's types at scale σ, paying `U[own, partner]` read from `env`. Its value is `Gₓ(U)`, its mass the side's demand. |
| `TimeDiscountingStage` | β = 0: the market is one-shot. |

## Results

Men `n = [1.0, 0.8, 0.6]`, women `m = [0.9, 0.9, 0.7]`, `σ_m = σ_w = 1`, surplus
`Φ[x, y] = −1 + 0.25·(x + y − 2) + λ·(x − 2)(y − 2)` at `λ = 0.5`:

```
equilibrium in 58 steps; ΣΛ men = 1.000000, ΣΛ women = 1.000000
men's mass by type:   [1.0, 0.8, 0.6]  (given [1.0, 0.8, 0.6])
women's mass by type: [0.9, 0.9, 0.7]  (given [0.9, 0.9, 0.7])
Choo–Siow identity gap = 8.32e-11; social surplus primal = 5.844880, dual = 5.844880
matches μ[x, y] (rows men, columns women), then singles:
  x = 1   0.2654  0.2252  0.1531   single 0.3562
  x = 2   0.1878  0.2046  0.1786   single 0.2290
  x = 3   0.1207  0.1688  0.1892   single 0.1213
  single  0.3261  0.3014  0.1790

complementarity λ   same-type share   singles share
   0.00            0.3346          0.3121
   0.50            0.3893          0.3088
   1.00            0.4452          0.3006
   2.00            0.5494          0.2743
```

Every agent is single or matched, type by type. The matching satisfies the Choo–Siow identity
`(σ_m + σ_w)·log μ_xy = Φ_xy + σ_m·log μ_x0 + σ_w·log μ_0y`, and the social surplus computed from
it, `Σ μΦ` less each side's entropy of choice, equals the dual summed from the two blocks' values,
as the paper's duality requires. Higher types, whose matches produce more, stay single less often.
With no complementarity the surplus is additive, the matching is the product of a function of
the man's type and one of the woman's, and the same-type share is near a third; as λ rises the market sorts positively and fewer stay single, since sorting raises the surplus
couples can share.

## Run

```bash
julia --project=. examples/galichon_salanie/steady_state.jl
```
