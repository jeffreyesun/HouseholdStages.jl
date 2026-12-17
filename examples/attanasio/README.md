# Attanasio (2000): (S,s) rules for car purchases

## Mechanism

A household holds a car and a liquid asset and earns a risky income. Each year the car may lose
value; the household then decides whether to keep it or replace it with a car of any value. A
replacement pays the price difference, loses a share of the old car's value on the trade-in and
pays a fixed cost, all out of liquid wealth, and the household consumes and saves what is left.
The transaction costs make purchases lumpy: the household lets its car depreciate inside a band and
buys up to the target only once the car's value falls below the band's lower edge.

## Chain

```
depreciate ∘ shock ∘ receipt ∘ choose ∘ pay ∘ set_car ∘ forget ∘ savings
```

| Stage | Library stage | Role |
|---|---|---|
| depreciate | `MarkovStage` on the car axis | A car worth d drops one value level with probability δ·d/0.25, so it loses 8% of its value a year in expectation. |
| shock | `MarkovStage` on the income axis | Three-state income risk. |
| receipt | `WealthChangeStage` on liquid wealth | Cash on hand (1 + r)·b + w·y. |
| choose | `ArgmaxStage` onto an auxiliary car-choice axis | Picks the car to hold this year, ruling out (reward −∞) any car whose outlay would leave less than ε = 0.05 of liquid wealth; the transaction moments sit here, where the old and new car are both visible. |
| pay | `WealthChangeStage` on liquid wealth | Pays (d′ − d) + τ·d + F on a replacement, nothing on keep. |
| set_car | `WealthChangeStage` on the car axis | Commits the chosen car. |
| forget | `ForgetfulSumStage` on the car-choice axis | Sums the auxiliary axis away. |
| savings | `ConsumptionSavingsStage` on liquid wealth | Chooses next year's liquid wealth; flow utility u(c) + θ·log(1 + d/d̄). |

Prices and returns are exogenous, so the steady state is one call to the inner solver.

## Results

Car values 0, 0.25, …, 3 (in units of mean income), β = 0.94, σ = 2, θ = 0.3, δ = 0.08, τ = 0.30,
F = 0.08, 80 liquid nodes:

```
  ΣΛ               = 1.000000
  mean liquid      = 0.4426
  mean car value   = 1.1493
  adjustment rate  = 0.0761 per year
  adjustment hazard by car value held:
    car = 0.00  (share 0.010)  →  P(adjust) = 0.4355
    car = 0.25  (share 0.069)  →  P(adjust) = 0.2406
    car = 0.50  (share 0.146)  →  P(adjust) = 0.1687
    car = 0.75  (share 0.194)  →  P(adjust) = 0.0993
    car = 1.00  (share 0.185)  →  P(adjust) = 0.0470
    car = 1.25  (share 0.141)  →  P(adjust) = 0.0170
    car = 1.50  (share 0.100)  →  P(adjust) = 0.0000
    car = 1.75  (share 0.066)  →  P(adjust) = 0.0000
    car = 2.00  (share 0.042)  →  P(adjust) = 0.0000
    car = 2.25  (share 0.025)  →  P(adjust) = 0.0000
    car = 2.50  (share 0.015)  →  P(adjust) = 0.0000
    car = 2.75  (share 0.006)  →  P(adjust) = 0.0000
    car = 3.00  (share 0.000)  →  P(adjust) = 0.0000
  share at the top car value (3.00) = 0.0002
  adjusters: mean car traded in = 0.5608, mean car bought = 1.7694
```

About one household in thirteen buys a car each year. The inaction band is visible in the hazard:
nobody holding a car worth 1.5 or more trades, and the hazard rises steadily as the car loses value
below that, from 0.02 at 1.25 to 0.44 at 0. Adjusters trade a car worth 0.56 on average for one worth
1.77. The lower edge of the band is not one value: it differs across households, so the hazard rises
gradually rather than jumping from 0 to 1. The run does not separate how much of that spread comes
from liquid wealth and how much from income.

The target is interior: 0.0002 of the mass reaches the top car value, and no household holding a
car worth 1.5 or more adjusts.

Relative to the paper: car values sit on a grid of 0.25 steps, depreciation is a random drop of
one level, the bounds of the band are the model's outcome rather than estimated, there is no car
credit, and prices and returns are exogenous.

## Run

```
julia --project=. examples/attanasio/steady_state.jl
```
