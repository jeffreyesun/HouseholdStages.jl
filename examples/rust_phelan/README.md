# Rust and Phelan (1997) — retirement and Social Security claiming

## Mechanism

Workers aged 51 to 90 cannot save or borrow, so each year they consume their income. From 62 they
choose each year between working another year and retiring to claim Social Security; at 70 everyone
still working claims. The benefit is fixed at claiming and grows with the claiming age: by 6⅔% a
year up to the normal age 65, by only 3% a year after it, the actuarially unfair delayed-retirement
credit of the 1980s. Health is good or bad; bad health lowers the wage, raises the disutility of work
and lowers survival. The choice carries Rust and Phelan's extreme-value taste shocks, so retirement
is a logit in the value of working on against the value of claiming now. The `:status` axis is 0 for
a worker and the claiming age for a retiree, so a retiree carries its benefit with it.

## Chain

```
health ∘ claim ∘ utility ∘ death ∘ discount ∘ aging ∘ birth
= MarkovStage ∘ LogitChoiceStage(:status) ∘ UtilityStage ∘ ExogenousExit ∘ TimeDiscountingStage ∘ AdvanceAgeStage ∘ EntryStage
```

on the layout `(health, status, exiting, age)`.

| Stage | Role |
|---|---|
| `MarkovStage` | the year's health draw on `:health` |
| `LogitChoiceStage` | a worker keeps working or moves to this age's claiming status, by a logit of scale `ε`; a retiree stays; the cost matrix per age is `Inf` on every other move |
| `UtilityStage` | log of the wage less the disutility of work, or log of the benefit claimed |
| `ExogenousExit` | survival `s(health, age)`, no bequest |
| `TimeDiscountingStage` | the discount factor `β` |
| `AdvanceAgeStage` | every cohort moves up one age; the oldest leave |
| `EntryStage` | 51-year-old workers in the stationary health distribution, scaled by life expectancy so the population is one |

## Results

```
  ΣΛ = 1.000000
  retirement hazard by age (3% credit after 65 / 8% credit):
    62: 0.014 / 0.009
    63: 0.072 / 0.051
    64: 0.186 / 0.106
    65: 0.645 / 0.158
    66: 0.780 / 0.384
    67: 0.876 / 0.667
    68: 0.934 / 0.854
    69: 0.967 / 0.943
    70: 1.000 / 1.000
  hazard 65 / hazard 64: 3.46 with the 3% credit, 1.49 with the 8% credit
  participation at 60 / 64: good health 1.000 / 0.860, bad health 1.000 / 0.138
```

Mass is conserved at one. The property checked is the 65 spike: under the 3% credit the hazard more
than triples between 64 and 65, because a year's delay past 65 is paid below its actuarial value;
with an 8% credit the jump nearly disappears and retirement spreads over later ages. Those in bad
health retire much earlier.

Relative to the paper: retirement and claiming are one decision, no one leaves work before 62, the
benefit does not depend on the earnings history, and there is no Medicare, employer pension, or
partial retirement. The 62 spike Rust and Phelan find comes from workers who would leave earlier but
cannot finance it; with no retirement before 62 and no other income here, it does not appear.

```
julia --project=. examples/rust_phelan/steady_state.jl
```
