# Mankiw and Reis (2002), "Sticky Information versus Sticky Prices: A Proposal to Replace the New Keynesian Phillips Curve"

## Mechanism

Prices are flexible, but information spreads slowly. Each quarter a share λ of firms, drawn at
random whatever has happened, take in all current information and recompute their prices. The rest
keep pricing on the information they had. A firm last updated j quarters ago sets its price to
E_{t−j}[p*_t], the expectation of its desired price given what it knew then. That is the price
minimising its expected squared gap from p*, the loss the paper's pricing rule comes from. Every
firm changes its price every quarter, following the plan it made at its last update.

Summed over vintages, these prices give the paper's sticky-information Phillips curve, with p* the
aggregate p + αy. That sum and the feedback through α are the caller's, outside the block. The block
is one firm's pricing on its information vintage, at the update hazard λ.

## Chain

```julia
shock ∘ age ∘ learn ∘ price ∘ belief ∘ loss ∘ discount
```

The chain runs over `(target, info, vintage, price)`, one pass a quarter. `target` is p* now, `info`
is p* at the last update, and `vintage` is the number of quarters since then.

| Stage | Role |
|---|---|
| `MarkovStage(:target)` | p* follows a Rouwenhorst AR(1). |
| `MarkovStage(:vintage)` | With probability λ the firm updates and its vintage resets to 0; otherwise it ages by one. The oldest vintage, J = 24, is absorbing. |
| `MarkovStage(:info)` | A firm that has just updated records the current p*. |
| `ArgmaxStage(:price)` | The firm sets any price, at no cost, on a grid of 121 nodes. |
| `MarkovStage(:target)` | p* is redrawn from the firm's belief, p(p*_t ∣ p*_{t−j}). |
| `UtilityStage` | The loss −(price − p*)². |
| `TimeDiscountingStage` | β = 0.99 a quarter. The firm's choice is static, so β moves no price. |

The block composes exported stages only.

### Values under beliefs, mass under the truth

The firm does not see p* between updates, but the block carries p* as an axis. The loss is paid at
it, so mass moves under the truth. The price choice must not read it. So after the choice and before
the loss, a `MarkovStage` on `:target` redraws p* from the firm's belief given its information and
vintage. Every column of the matrix is that belief: the j-step transition Pʲ from p* at the last update.

- **Backward**, the redraw takes the expectation of V under the belief. The value reaching the choice
  depends only on `(info, vintage)`, so the firm prices at E_{t−j}[p*_t], the same in every cell that
  differs only in p*.
- **Forward**, at the steady state, the redraw moves no mass. The firm's information is stale, but
  its expectation given that information is rational, and the update hazard ignores p*. So the firms
  at each `(info, vintage)` already hold p* in the belief's proportions. `post_belief − pre_belief`, the joint
  distribution leaving and entering the redraw, is the driver's check of that claim, and the driver
  asserts it.

The oldest vintage holds every firm last updated 24 or more quarters ago, 0.1% of them. Its belief is
the exact posterior given that coarser knowledge, the mixture of P^k over k ≥ J with weights
λ(1 − λ)^{k−J}. The redraw moves no mass there either.

The redraw moves no mass only at the steady state, or any distribution already consistent with the
firms' beliefs. Along a transition with a surprise to p*, it would overwrite the true p* with the
belief, so the block is for the steady state, not for impulse responses or Jacobians.

## Results

```
Mankiw and Reis (2002): pricing on information updated at rate λ = 0.25
  VFI iters = 1441, Λ iters = 119
  ΣΛ (the firms)                          : 1.000000000000
  belief redraw, max |ΔΛ| over cells      : 5.00e-16
  mean price                              : -4.34e-18
  pass-through of p* now into the price   : 0.6367  (closed form 0.6369)
  firms at the oldest vintage, 24+         : 0.0010  (closed form 0.0010)

  By vintage j, quarters since the last update
     j    share   (λ(1−λ)ʲ)    slope on p*ₜ₋ⱼ  (ρʲ)    mean gap², ×1e4  (var(p*)(1−ρ²ʲ))
     0   0.2500   (0.2500)      1.0000       (1.0000)    0.000            (0.000)
     1   0.1875   (0.1875)      0.9000       (0.9000)    1.000            (1.000)
     2   0.1406   (0.1406)      0.8031       (0.8100)    1.810            (1.810)
     3   0.1055   (0.1055)      0.7344       (0.7290)    2.467            (2.466)
     4   0.0791   (0.0791)      0.6500       (0.6561)    2.998            (2.998)
     5   0.0593   (0.0593)      0.5969       (0.5905)    3.428            (3.428)
     6   0.0445   (0.0445)      0.5344       (0.5314)    3.777            (3.777)
     7   0.0334   (0.0334)      0.4844       (0.4783)    4.060            (4.059)
     8   0.0250   (0.0250)      0.4344       (0.4305)    4.289            (4.288)

  Response k quarters after a unit innovation in p*
     k    p*      average price   (ρᵏ(1 − (1−λ)^{k+1}))
     0   1.000   0.250           (0.250)
     1   0.900   0.394           (0.394)
     2   0.810   0.467           (0.468)
     3   0.729   0.498           (0.498)
     4   0.656   0.500           (0.500)
     5   0.590   0.485           (0.485)
     6   0.531   0.460           (0.461)
     7   0.478   0.430           (0.430)
     8   0.430   0.398           (0.398)
     9   0.387   0.366           (0.366)
    10   0.349   0.334           (0.334)
    11   0.314   0.304           (0.304)
    12   0.282   0.276           (0.276)
```

Mass is one, and the belief redraw moves none to machine precision. The vintage shares are the
paper's λ(1 − λ)ʲ. A firm of vintage j prices at ρʲ times p* at its last update, its rational
forecast, and its mean squared gap grows with j as var(p*)(1 − ρ²ʲ). The slopes miss ρʲ by about 1% in
the rows shown, and by more at old vintages, where ρʲ times p*'s grid step shrinks toward the price
grid's spacing; the gaps match to within 0.04%.

The last table is the paper's slow diffusion of news, in this block's terms. The average price takes
in an innovation in p* only as firms update: a quarter of it on impact, ρᵏ(1 − (1 − λ)^{k+1}) after k
quarters. It keeps rising for four quarters while p* itself decays, peaking at half the innovation.
The table builds this from the steady state's vintage shares and slopes, without running the block
along a transition. The paper's delayed peak in inflation needs p* driven by money growth, which a
stationary p* does not have.

Relative to the paper:

- The paper's p* is the nominal aggregate p + αy, driven by money growth, and has no stationary
  distribution. Here p* is a stationary AR(1), ρ = 0.9, read either as an idiosyncratic desired price
  or as the aggregate one. The block's Λ is then the joint law of (p*, information, vintage) for a
  random firm at a random date; the cross-section at one date given the aggregate history is the
  caller's.
- The loss is the paper's quadratic approximation, with its scale normalised.
- Firms last updated 24 or more quarters ago share one vintage and its belief.
- The price is chosen on a grid of 121 nodes.

## Run

```bash
julia --project=. examples/mankiw_reis/steady_state.jl
```

## References

- Mankiw and Reis (2002), "Sticky Information versus Sticky Prices: A Proposal to Replace the New
  Keynesian Phillips Curve," *Quarterly Journal of Economics* 117(4), 1295–1328.
- Arcidiacono (2004), "Ability Sorting and the Returns to College Major," *Journal of Econometrics*
  121(1–2), 343–375, for the belief redraw.
