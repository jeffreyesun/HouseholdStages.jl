# Bhutta and Keys (2016) — interest rates and equity extraction during the housing boom

## Mechanism

A homeowner holds liquid wealth `a`, a mortgage balance `m` locked at the contract rate `r_lock`,
and a house whose price `hp` follows a Markov process; the market mortgage rate `r_mkt` and labour
income follow Markov processes too. Each period the household may keep its loan or refinance into
any balance `m'` at the current market rate, paying a fixed cost `κ`. A cash-out refinance
(`m' > m`) extracts equity and is allowed only while `m'/hp ≤ θ_ltv`; a household with no loan takes
out a new one the same way. Every loan amortises a share `φ` a period. Keeping pays interest at the
locked rate plus the amortisation; refinancing receives the principal change, pays `κ`, and pays
interest at the market rate plus the amortisation. A choice whose payment would leave less than `ε`
of liquid wealth is not available; keeping the loan always is. The household then chooses
consumption and liquid saving `a' ≥ 0`. Because balances run down, a household that wants to stay
indebted must take equity out again, at a cost `κ`. Rising house
prices loosen the cap and falling market rates make the new loan cheaper, so equity extraction rises
with house prices and when rates fall.

## Chain

```
MarkovStage(:income) ∘ MarkovStage(:mkt) ∘ MarkovStage(:hp) ∘ WealthChangeStage ∘ ArgmaxStage(:refi) ∘ BorrowingConstraintStage ∘ WealthChangeStage ∘ WealthChangeStage(:mortgage) ∘ WealthChangeStage(:lock) ∘ ForgetfulSumStage(:refi) ∘ ConsumptionSavingsStage
```

| Stage | Role |
|---|---|
| `MarkovStage(:income)` | Two-state labour income. |
| `MarkovStage(:mkt)` | Market mortgage rate, three states. |
| `MarkovStage(:hp)` | House price, three states. |
| `WealthChangeStage` | Cash on hand `(1+r_a)·a + y`. |
| `ArgmaxStage(:refi)` | Grows the auxiliary `:refi` axis from (keep) to (keep, m_1 … m_K): keep the loan or refinance into balance `m_k`. |
| `BorrowingConstraintStage` | A cash-out above `θ_ltv·hp`, or a payment leaving less than `ε` of liquid wealth, is infeasible. |
| `WealthChangeStage` | Pays `(r_lock + φ)·m` on a kept loan, or receives `m_k − m` and pays `κ + (r_mkt + φ)·m_k` on a new one. |
| `WealthChangeStage(:mortgage)` | Sets the balance to `(1−φ)·m` on a kept loan and `(1−φ)·m_k` on a new one. |
| `WealthChangeStage(:lock)` | Resets the locked rate to the market rate on a refinance. |
| `ForgetfulSumStage` | Collapses `:refi`. |
| `ConsumptionSavingsStage` | CRRA consumption and liquid saving. |

The choice leaf reports, at its end, the refinancing mass and the mass facing the choice by locked
and market rate, the cash-out mass by locked and market rate, and the cash-out mass, the owners and
the equity extracted by house price.

## Results

Baseline `β = 0.93`, `σ = 2`, `r_a = 0.02`, `κ = 0.05`, `θ_ltv = 0.60`, `φ = 0.05`, `ε = 0.02`,
market rates `(0.03, 0.05, 0.07)`, house prices `(3, 4, 5)`, balances `0, 0.5, …, 3`, 50 liquid
wealth points on `[0, 10]`:

```
  ΣΛ                  = 1.00000000
  mean liquid wealth  = 0.5973
  mean mortgage       = 1.1656
  mean locked rate    = 0.0394
  refinancing rate    = 0.1031,  cash-out rate = 0.0824
  cash-out rate by house price [3.0, 4.0, 5.0]: [0.0577, 0.0807, 0.1097]
  equity extracted by house price:  [0.0413, 0.0649, 0.1203]
  refinancing rate, market rate below / at / above the locked rate: 0.3345 / 0.1253 / 0.0462
  cash-out rate, market rate below / at / above the locked rate:    0.2054 / 0.1058 / 0.0407
  extraction rises with house prices      = true
  refinancing highest when rates have fallen = true
  cash-out highest when rates have fallen    = true
```

The properties checked: the cash-out rate nearly doubles and the equity extracted triples from the
lowest to the highest house price, and 21% of households whose locked rate exceeds the market rate
take equity out, against 11% when the two are equal and 4% when the market rate is higher. Most
refinancing is cash-out (0.082 of the 0.103). Amortisation is what makes balances turn over: with
`φ = 0` the same run has no refinancing at all, every household sitting at a balance of 3 locked at
the lowest rate. The cash-out rate counts a household with no loan taking out
a new one.

Relative to the paper: mortgages amortise at a constant share rather than on a fixed schedule,
balances sit on seven levels, the rate and house-price processes have three states, there is no
default, moving or housing consumption, and prices are exogenous (partial equilibrium).

Run, from `HouseholdStages/`:

```
julia --project=. examples/bhutta_keys/steady_state.jl
```
