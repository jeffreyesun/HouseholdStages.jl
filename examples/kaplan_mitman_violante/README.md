# Kaplan, Mitman and Violante (2020): The housing boom and bust: model meets evidence

## Mechanism

A household holds total wealth, its house valued at the price q plus its net bond position. It rents
or owns a small or a large house, and is either in good credit standing or excluded after a default.
Negative net bonds are a mortgage at the mortgage rate; at the end of each period an owner's
mortgage may not exceed 95% of its house value, and a renter may buy only if its wealth covers the
down payment. An owner lives in its own house, so its housing services are the house it holds; a
renter rents whatever services it likes at a fixed rent. Each period the house is revalued; an owner
whose wealth the revaluation has pushed below zero may default, losing its house and its mortgage,
paying a utility penalty and losing access to mortgages until it is readmitted; an owner may sell
and a renter in good standing may buy; and the household consumes and saves. House prices, and the
beliefs about them, are the caller's: the path handed to the transition solver is the path
households expect.

## Chain

```
price ∘ default ∘ foreclose ∘ repossess ∘ sell ∘ buy ∘ income ∘ savings ∘ collateral ∘ readmit ∘ shock
```

| Stage | Library stage | Role |
|---|---|---|
| price | `AssetPriceChangeStage` on the housing axis | Revalues the house: wealth + (q − q_last)·h. |
| default | `DefaultStage` on the credit-status axis | A household in good standing may default at a utility penalty; an excluded one stays excluded. Carries the excluded mass before and after. |
| foreclose | `WealthChangeStage` on wealth | A defaulter loses its house and its mortgage: wealth ↦ max(wealth − q·h, 0). |
| repossess | `WealthChangeStage` on the housing axis | A defaulter becomes a renter. |
| sell | `SellHomeStage` | An owner keeps its house or becomes a renter. |
| buy | `ArgmaxStage` on the housing axis | A renter in good standing buys a house whose down payment it can cover, or keeps renting; an owner keeps its house. |
| income | `WealthChangeStage` on wealth | Interest on net bonds wealth − q·h (the mortgage rate when negative) and labour income, less the owner's maintenance and depreciation. |
| savings | `ConsumptionSavingsStage` on wealth | Chooses next period's total wealth. A renter's utility is the log CES indirect utility of its spending on goods and rented services; an owner's is the log CES bundle of its spending on goods and the services of its own house. Carries spending. |
| collateral | `BorrowingConstraintStage` | Rules out ending the period with a renter in debt or an owner's mortgage above 95% of its house value. |
| readmit | `MarkovStage` on the credit-status axis | An excluded household regains good standing with probability 0.2 a year. |
| shock | `MarkovStage` on the income axis | Three-state income risk. |

The buying gate is an `ArgmaxStage` rather than `BuyHomeStage` because it depends on wealth and
credit status as well as on tenure.

steady_state.jl solves the steady state at q₀ = 2, then the boom: households come to believe that
prices will rise by 7.5% of q₀ a year for eight years and then stay put, and for four years they
do. Beliefs then collapse and prices return to q₀ at once, in a second transition from the
distribution the boom left.

## Results

β = 0.95, r = 0.02, r_m = 0.04, rent 0.11 per unit, maximum LTV 0.95, default penalty 0.2,
45 wealth nodes of which 9 lie below zero. The consumption column is spending: goods plus rent for a
renter, goods for an owner.

```
  ΣΛ (steady state) = 1.000000
  year   price   ownership   LTV      consumption   defaults
    0    2.000   0.5759      0.6107   0.9116        0.00000
    1    2.150   0.8052      0.6755   0.9465        0.00000
    2    2.300   1.0000      0.7240   0.9634        0.00000
    3    2.450   1.0000      0.7285   0.9873        0.00000
    4    2.600   1.0000      0.7256   0.9991        0.00000
    5    2.000   0.2950      0.6387   0.8472        0.28235
    6    2.000   0.3043      0.6418   0.8958        0.00000
    7    2.000   0.3220      0.6483   0.9047        0.00000
    8    2.000   0.3502      0.6584   0.9068        0.00000
    9    2.000   0.3746      0.6620   0.9079        0.00000
   10    2.000   0.4017      0.6624   0.9067        0.00000
  ΣΛ after the bust = 1.000000
```

In the steady state 58% of households own, giving up the choice of how much housing to consume, and
paying the 4% mortgage rate on what they borrow, to save the rent. The price path is imposed, so
what the boom shows is the households' response to it: believing in capital gains of 7.5% of q₀ a
year, well above the 4% mortgage rate, every household owns by the second year, the average loan-to-
value ratio rises from 0.61 to 0.73, and spending rises from 0.91 to 1.00. When beliefs collapse and
prices fall 23%, owners whose wealth the fall pushes below zero default: 28% of households in that
year. Ownership falls to 30% and recovers to 40% five years later as excluded households are
readmitted and buy again; spending falls to 0.85 and returns to 0.91. Defaults occur only in the
year of the fall, when the price change pushes wealth below zero, the leverage channel of the paper.

Simplified relative to the paper: a one-period mortgage rolled over under the LTV limit, in place
of long-term mortgages; two house sizes and no transaction costs; no utility premium from owning
beyond the services of the house; rent fixed; exogenous prices; no life cycle; and the boom's
beliefs entered as the perfect-foresight path the household is handed, rather than as shocks to
the expected path of housing demand.

## Run

```
julia --project=. examples/kaplan_mitman_violante/steady_state.jl
```
