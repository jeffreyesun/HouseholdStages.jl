# Lee and Seshadri (2019) — on the intergenerational transmission of economic status

## Mechanism

A parent with human capital `hp` earns `w·hp` in each of J = 4 childhood stages of its child and
splits it between its own consumption and spending `i` on the child. The child's skill moves by a
stage-specific technology `hc' = A_j · hc^{φ_j} · i^{γ_j}`, so the skill reached in one stage raises
the productivity of investment in the next. After the last stage the grown child becomes the next
parent and a newborn arrives with a skill drawn from a fixed log-normal distribution, independent
of its parent. One period of the block is one generation; the parent values the dynasty's
continuation at the altruism factor `α`. Richer parents invest more, and that alone transmits
status across generations.

## Chain

```
ArgmaxStage(:hc; stage 1) ∘ TimeDiscountingStage(β) ∘ ArgmaxStage(:hc; stage 2) ∘ TimeDiscountingStage(β) ∘ ArgmaxStage(:hc; stage 3) ∘ TimeDiscountingStage(β) ∘ ArgmaxStage(:hc; stage 4) ∘ MarkovStage(:hp) ∘ MarkovStage(:hc) ∘ TimeDiscountingStage(α)
```

Stage `j`'s `ArgmaxStage` has the reward `log(w·hp − i_j(hc, hc'))`.

| Stage | Role |
|---|---|
| `ArgmaxStage` (one per childhood stage) | The parent picks the child's next skill `hc'`; the reward is the log of earnings less the investment `i_j = (hc'/(A_j·hc^{φ_j}))^{1/γ_j}` that stage `j`'s technology requires, ruled out where it exceeds earnings. |
| `TimeDiscountingStage(β)` | Discounting between childhood stages. |
| `MarkovStage(:hp)` | The grown child becomes the parent: every cell moves to the parent level equal to the child's skill. |
| `MarkovStage(:hc)` | A newborn's skill is drawn from `G`, whatever the previous child's was. |
| `TimeDiscountingStage(α)` | Altruism toward the next generation. |

Each investment stage reports spending by parental skill (an `at_start` moment reading the chosen
destination); the last reports the joint distribution of parent and grown child.

## Results

Baseline `w = 1`, `β = 0.80`, `α = 0.60`, `A = (1.6, 1.5, 1.4, 1.3)`, `φ = (0.70, 0.80, 0.85,
0.90)`, `γ = (0.30, 0.25, 0.20, 0.15)`, newborn log skill `N(0, 0.4²)`, 50 log-spaced skill points
on `[0.1, 5]`:

```
  ΣΛ                  = 1.00000000
  mean parental skill = 1.3805
  mean spending by stage = [0.2404, 0.3001, 0.3372, 0.3483]
  spending by parental-skill tercile (low, mid, high):
    stage 1: [0.1737, 0.2237, 0.3031]
    stage 2: [0.2129, 0.2844, 0.3761]
    stage 3: [0.2403, 0.3160, 0.4253]
    stage 4: [0.2614, 0.3324, 0.4242]
  spending rises with parental skill in every stage = true
  intergenerational elasticity of skill = 0.6958
```

The properties checked: spending on the child rises with parental skill in every stage, and
although newborn skill is independent of the parent, the investment channel produces an
intergenerational elasticity of human capital of about 0.7, positive and below one. Spending
rises across childhood stages as the child's skill makes investment more productive.

Run, from `HouseholdStages/`:

```
julia --project=. examples/lee_seshadri/steady_state.jl
```
