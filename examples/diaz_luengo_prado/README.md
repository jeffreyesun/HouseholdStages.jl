# Díaz and Luengo-Prado (2008), "On the user cost and homeownership"

## Mechanism

A household with persistent income risk holds a net financial position `a` (negative is a mortgage)
and a tenure: renting, or owning a home of size 2 or 4. Each period it chooses to keep its tenure,
sell and rent, or buy. Buying pays the price `q·h` and a buying cost `φ_b·q·h` once, financed by a
mortgage of at most `(1 − θ)·q·h`, so the down payment `θ·q·h` must come out of wealth; selling
returns the home's value less a selling cost `φ_s·q·h`. Owners pay maintenance `δ·q·h` and the
mortgage rate `r_m` on debt, above the saving rate `r`; renters pay rent `R·s_rent`. Utility is CRRA
over a Cobb–Douglas composite of consumption and the housing service. Because the price is paid once,
the per-period cost of owning differs across owners with their leverage and with how long they hold
the home, and the transaction costs make owners keep their homes through most income changes. Prices
are exogenous.

## Chain

```
shock ∘ receipt ∘ choose ∘ downpay ∘ trade ∘ settle ∘ forget ∘ keep_up ∘ savings ∘ collat
= MarkovStage(:income) ∘ WealthChangeStage(:wealth) ∘ ArgmaxStage(:tenure_choice) ∘ BorrowingConstraintStage
  ∘ WealthChangeStage(:wealth) ∘ WealthChangeStage(:h) ∘ ForgetfulSumStage(:tenure_choice)
  ∘ WealthChangeStage(:wealth) ∘ ConsumptionSavingsStage ∘ BorrowingConstraintStage
```

| Stage | Built with | Role |
|---|---|---|
| shock | `MarkovStage` (`:income`) | Three-state persistent income. |
| receipt | `WealthChangeStage` (`:wealth`) | Cash on hand `(1 + r)·a + w·y`, at `r_m` when `a < 0`. |
| choose | `ArgmaxStage` (`:tenure_choice`) | Picks the target tenure on an auxiliary axis (1 → 3 levels); the current tenure means keep. |
| downpay | `BorrowingConstraintStage` | Rules out a purchase whose cash after the trade does not cover the new home's mortgage floor, its upkeep and a small consumption margin: the down-payment requirement. Carries the `at_start` moments `buying`, `moving` and `choosing` by `(wealth, h, income)`. |
| trade | `WealthChangeStage` (`:wealth`) | On a change of tenure, credits the old home's value net of `φ_s` and debits the new one's price and `φ_b`; reads the old tenure and the choice. |
| settle | `WealthChangeStage` (`:h`) | Moves tenure to the chosen level. |
| forget | `ForgetfulSumStage` (`:tenure_choice`) | Collapses the auxiliary choice axis. |
| keep_up | `WealthChangeStage` (`:wealth`) | Owners pay maintenance, renters pay rent. |
| savings | `ConsumptionSavingsStage` (`:wealth`) | Chooses `a'`; utility reads the housing service of the tenure `h`. |
| collat | `BorrowingConstraintStage` | End-of-period collateral constraint `a' ≥ −(1 − θ)·q·h`, so renters cannot borrow. |

The ratio of `buying` (or `moving`) to `choosing` in a cell is the share of that cell choosing to buy
(or to change tenure); the driver reads the buy and sell rates and the buy thresholds from these
arrays, with wealth there being cash on hand. The wealth grid has a linear borrowing segment whose nodes include each size's collateral floor, and a
log-spaced saving segment up to 30.

## Results

At `β = 0.93`, `σ = 2`, `ξ = 0.2`, `r = 0.03`, `r_m = 0.05`, `q = 1`, `θ = 0.2`, `φ_b = 0.02`,
`φ_s = 0.06`, `δ = 0.015`, `R = 0.05`, `s_rent = 1.5`, income `[0.5, 1.0, 1.6]`:

```
mass(Λ)              = 1.000000
ownership rate       = 0.7666
mean wealth / house  = -0.4778 / 3.0662
mean mortgage        = 0.8323
buy rate (renters)   = 0.0692 per period
sell/resize (owners) = 0.0211 per period
buy threshold, cash on hand by income [0.5, 1.0, 1.6] = [NaN, 2.23, 1.84]  (down payment + buying cost on h = 2: 0.44)
richest populated renter, cash on hand by income = [1.84, 2.38, 3.02]  (NaN threshold: no populated renter buys)
ownership by income  = [0.543, 0.774, 0.98]
ownership by net worth [<0.5, 0.5–1.5, 1.5–3, 3–6, ≥6] = [0.0, 0.684, 1.0, 1.0, 1.0]
user cost (share of value), owners p10/p50/p90 = 0.0467 / 0.0507 / 0.0597
user cost by LTV [0, (0,0.5), ≥0.5] = [0.0467, 0.0517, 0.0593]
```

The same household without transaction costs:

```
ownership rate       = 0.8601
sell/resize (owners) = 0.0995 per period
buy threshold        = [NaN, 1.28, 1.49]
```

The buy threshold at an income level is the lowest cash on hand among populated renter cells (cells
with positive mass entering the choice) where most of the mass buys; cells no household reaches are
left out, so the threshold is the lowest point of the buying region that the distribution reaches.

Properties checked:

- Ownership rises with income (54%, 77%, 98%) and with net worth, with a wealth threshold: no household
  with net worth below 0.5 owns. A renter buys only once its cash on hand passes a threshold well
  above the down payment plus buying cost (0.44 for the small home): 2.23 at middle income and 1.84 at
  high income. No low-income renter buys while low-income: the richest of them holds 1.84 in cash on
  hand, short of what a low-income renter needs, so renters buy after a rise in income.
- The user cost of owning (maintenance, the mortgage rate on the debt-financed share, the saving rate
  on the equity share, and the transaction costs amortised over the expected holding period) varies
  across owners from 4.7% to 6.0% of the home's value between the 10th and 90th percentiles, rising with
  the loan-to-value ratio.
- Transaction costs create an inaction band: owners sell or resize 2.1% of periods with them and 10.0%
  without, and renters wait for more wealth before buying.

Run (under a minute, mostly compilation):

```
julia --project=. examples/diaz_luengo_prado/steady_state.jl
```
