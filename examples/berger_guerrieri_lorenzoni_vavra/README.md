# Berger, Guerrieri, Lorenzoni and Vavra (2018): House prices and consumer spending

## Mechanism

A household holds total wealth, its house valued at the price q plus its net bond position, and
either rents or owns a small or a large house. Each period its house is revalued at the new price;
an owner may sell and a renter may buy; it receives labour income, interest on net bonds (at the
mortgage rate when they are negative) and the net rental value of the house it owns; and it splits
its spending between goods and housing services and saves the rest. Rent moves with the price. A
rise in the house price raises an owner's wealth by the change in the value of its house, and the
BGLV formula approximates the consumption response as that wealth change times the owner's
marginal propensity to consume, so the elasticity of aggregate consumption to the house price is
Σ MPC·q·h / C.

## Chain

```
price ∘ sell ∘ buy ∘ income ∘ savings ∘ shock
```

| Stage | Library stage | Role |
|---|---|---|
| price | `AssetPriceChangeStage` on the housing axis | Revalues the house: wealth + (q − q_last)·h. |
| sell | `SellHomeStage` | An owner keeps its house or becomes a renter. |
| buy | `BuyHomeStage` | A renter buys either size or keeps renting; an owner keeps its house. |
| income | `WealthChangeStage` on wealth | Interest on net bonds wealth − q·h, labour income, the owner's rent net of maintenance and depreciation, and any one-off transfer. |
| savings | `ConsumptionSavingsStage` on wealth | Chooses next period's total wealth; log CES indirect utility of spending. Carries consumption and mass by cash on hand and tenure. |
| shock | `MarkovStage` on the income axis | Three-state income risk. |

The price path is the caller's. steady_state.jl solves the steady states at q₀ and at q₁ = 1.05·q₀,
then two transitions from the first: an unexpected permanent rise in the price to q₁, closed by the
value at q₁, and a one-off transfer of 0.01 at the unchanged price, which gives the MPC of each
tenure.

## Results

β = 0.95, q₀ = 2, rent/price = 0.07, r = 0.03, r_m = 0.06, 40 wealth nodes:

```
  ΣΛ                 = 1.000000
  ownership rate     = 0.9044
  mean house size    = 1.4003
  mean wealth        = 2.3993
  aggregate C        = 1.1214
  tenure        share    MPC      house value   MPC·q₀·h·share / C
  renter        0.096    0.449    0.00          0.0000
  small owner   0.408    0.096    2.00          0.0696
  large owner   0.496    0.125    4.00          0.2215
  impact elasticity of C to the house price = 0.1966
  BGLV benchmark Σ MPC·q₀·h / C             = 0.2912
```

A 5% rise in house prices raises aggregate consumption on impact with an elasticity of 0.20. The
BGLV benchmark built from the owners' MPCs and house values is 0.29, and the response falls a third
short of it: the formula gets the sign here but not the magnitude. In the benchmark, the response is
concentrated where housing wealth and MPCs are large together: large owners carry three quarters of
it. Renters, the poorest households, have an MPC of 0.45 but no house to revalue. Two features of
this version lie outside the formula and may account for the gap, though the run does not separate
them: rent rises with the price, raising the cost of housing services for every household, and
tenure is chosen afresh each period without transaction costs.

Relative to the paper: the size of the house owned does not enter utility. Every household buys
housing services at the rent out of its spending, and an owner receives its house's rental value as
income, as if it rented its house out and rented back what it consumes. Owning is then a portfolio
choice: a house is an asset returning the rent net of maintenance and depreciation, which the
household can trade every period at no cost, while in BGLV an owner consumes its own house's
services and adjusts it only at a cost. The other simplifications: two house sizes, no transaction
costs on buying or selling, a mortgage charged implicitly on negative net bonds with no collateral
limit beyond non-negative total wealth, exogenous prices and rents, and an infinitely lived
household rather than a life cycle.

## Run

```
julia --project=. examples/berger_guerrieri_lorenzoni_vavra/steady_state.jl
```
