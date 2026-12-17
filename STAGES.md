# Stages

This file lists every stage which comes pre-packaged with HouseholdStages.jl.

They are all constructed from a small set of "Primitive stages", which implement the basic building blocks of a typical household
block. There two kinds of primitive stages: exogenous Markov kernels and choice stages. "Derived stages" are implemented as wrappers around primitive stages, or sets of primitive stages. "Opposites" are constructed by essentially changing a sign in a stage, by which entry becomes exit, for instance. "Firm stages" are simply relabellings of household stages in the language of firm dynamics, by which "saving" becomes "investment", for instance.


## Contents

- [Primitive stages](#primitive-stages)
  - [Exogenous transitions](#exogenous-transitions)
  - [Choice stages](#choice-stages)
- [Derived stages](#derived-stages)
- [Opposites](#opposites)
- [Firm stages](#firm-stages)

## Primitive stages
### Exogenous transitions

| Stage | Definition | Examples |
|---|---|---|
| `DeterministicContinuousStage` | Deterministic evolution of each household to a new state along a continuous axis, with some options for how interpolation is handled. | [campbell_viceira](examples/campbell_viceira/), [mazzocco](examples/mazzocco/) |
| `MarkovStage` | Exogenous stochastic transition across states via a transition matrix. Columns need not sum to one; if they do not, the lost mass is simply exit. | [aiyagari](examples/aiyagari/), [aiyagari_mit_shock](examples/aiyagari_mit_shock/), [akcigit_kerr](examples/akcigit_kerr/), [arcidiacono](examples/arcidiacono/), [arellano_bai_zhang](examples/arellano_bai_zhang/), … |
| `UtilityStage` | Adds a utility vector to V and leaves Λ unchanged. | [akcigit_kerr](examples/akcigit_kerr/), [arcidiacono](examples/arcidiacono/), [artuc_chaudhuri_mclaren](examples/artuc_chaudhuri_mclaren/), [bachmann_caballero_engel](examples/bachmann_caballero_engel/), [bayer_ferreira_mcmillan](examples/bayer_ferreira_mcmillan/), … |
| `PointwiseScaleStage` | Pointwise multiplies V by one factor and Λ by another. | [barro_becker](examples/barro_becker/), [carroll_buffer_stock](examples/carroll_buffer_stock/), [constantinides_duffie](examples/constantinides_duffie/), [de_la_croix_doepke](examples/de_la_croix_doepke/), [epstein_zin](examples/epstein_zin/), … |
| `EntryStage` | Adds a vector of "new mass" to Λ and leaves V unchanged. | [akcigit_kerr](examples/akcigit_kerr/), [arcidiacono](examples/arcidiacono/), [auerbach_kotlikoff](examples/auerbach_kotlikoff/), [campbell_cocco](examples/campbell_cocco/), [campbell_viceira](examples/campbell_viceira/), … |
| `IdentityStage` | Leaves V and Λ unchanged. | — |


### Choice stages

| Stage | Definition | Choice Variables | Examples |
|---|---|---|---|
| `ArgmaxStage` | Each household chooses a new state along one discrete axis, maximizing the sum of V and a reward defined at the origin-destination pair level. | a discrete level (discrete) | [arellano_bai_zhang](examples/arellano_bai_zhang/), [arellano_default](examples/arellano_default/), [attanasio](examples/attanasio/), [bachmann_caballero_engel](examples/bachmann_caballero_engel/), [barro_becker](examples/barro_becker/), … |
| `ContinuousArgmaxStage` | Each household chooses a new state along one continuous axis, maximising the sum of the interpolated V and a reward defined as a function of origin and destination. | a level (continuous) | [cash_in_advance](examples/cash_in_advance/), [lagos_wright](examples/lagos_wright/), [laibson](examples/laibson/), [money_in_utility](examples/money_in_utility/), [temptation](examples/temptation/), … |
| `LogitChoiceStage` | Each household splits its mass over different levels along one discrete, as they would if they drew i.i.d. preference shocks for each potential destination, maximizing the sum of V, the preference shock, and a reward defined at the origin-destination pair level. | a destination (logit) | 20: [arcidiacono](examples/arcidiacono/), [bayer_ferreira_mcmillan](examples/bayer_ferreira_mcmillan/), [caballero_engel](examples/caballero_engel/), [caballero_engel_haltiwanger](examples/caballero_engel_haltiwanger/), [caplin_dean_leahy](examples/caplin_dean_leahy/), … |
| `MeanPreservingSpreadStage` | Each household chooses the *variance* of a mean-preserving Gaussian shock to its next position on one axis, and its mass spreads accordingly, subject to a cost or reward that depends on the chosen variance. | a variance or loading (continuous) | 4: [costly_diffusion](examples/costly_diffusion/), [mackowiak_wiederholt](examples/mackowiak_wiederholt/), [mackowiak_wiederholt_2009](examples/mackowiak_wiederholt_2009/), [rational_inattention](examples/rational_inattention/) |
| `GaussianLoadingStage` | Each household chooses the weight or loading it puts on a transition along a continuous axis, such as the choice of a portfolio share allocated toward a risky asset. The loading can carry a utility reward or cost of its own. | a spread or loading (continuous) | 10: [cara_normal](examples/cara_normal/), [catherine](examples/catherine/), [cocco_gomes_maenhout](examples/cocco_gomes_maenhout/), [entrepreneurship](examples/entrepreneurship/), [gomes_michaelides](examples/gomes_michaelides/), … |
| `MixingStage` | Each household chooses the weight of a lottery between two transitions along the same axis, subject to a convex cost. | a probability (hazard) | 7: [akcigit_kerr](examples/akcigit_kerr/), [calvet_campbell_sodini](examples/calvet_campbell_sodini/), [hopenhayn_nicolini](examples/hopenhayn_nicolini/), [klette_kortum](examples/klette_kortum/), [pissarides_search_intensity](examples/pissarides_search_intensity/), … |

## Derived stages

| Stage | Definition | Choice Variables | Examples |
|---|---|---|---|
| `TimeDiscountingStage` | Multiplies V by a discount factor β and leaves Λ unchanged. Built from `PointwiseScaleStage`. | — | 71: [akcigit_kerr](examples/akcigit_kerr/), [arcidiacono](examples/arcidiacono/), [arellano_bai_zhang](examples/arellano_bai_zhang/), [arellano_default](examples/arellano_default/), [artuc_chaudhuri_mclaren](examples/artuc_chaudhuri_mclaren/), … |
| `ConsumptionSavingsStage` | Each cell chooses next-period wealth off the grid and consumes the rest of its cash on hand; the continuation is discounted by β. Built from `ContinuousArgmaxStage ∘ TimeDiscountingStage`. | a level (continuous) | 106: [aiyagari](examples/aiyagari/), [aiyagari_mit_shock](examples/aiyagari_mit_shock/), [attanasio](examples/attanasio/), [auclert_revaluation](examples/auclert_revaluation/), [auerbach_kotlikoff](examples/auerbach_kotlikoff/), … |
| `WealthChangeStage` | Moves each cell's wealth deterministically to a given function of its state and the period's prices. Built from `DeterministicContinuousStage`. | none (an exogenous move) | 93: [arellano_bai_zhang](examples/arellano_bai_zhang/), [arellano_default](examples/arellano_default/), [attanasio](examples/attanasio/), [auclert_revaluation](examples/auclert_revaluation/), [auerbach_kotlikoff](examples/auerbach_kotlikoff/), … |
| `IncomeStage` | Moves wealth to cash on hand, by default (1 + r)·wealth + w·income. Built from `WealthChangeStage`. | none (an exogenous move) | 44: [aiyagari](examples/aiyagari/), [aiyagari_mit_shock](examples/aiyagari_mit_shock/), [auclert_revaluation](examples/auclert_revaluation/), [becker_tomes](examples/becker_tomes/), [borrowing_constraint](examples/borrowing_constraint/), … |
| `AssetPriceChangeStage` | Adds to each cell's wealth the change in an asset's price times its holdings of that asset. Built from `WealthChangeStage`. | none (an exogenous move) | 3: [berger_guerrieri_lorenzoni_vavra](examples/berger_guerrieri_lorenzoni_vavra/), [jmp_fresh](examples/jmp_fresh/), [kaplan_mitman_violante](examples/kaplan_mitman_violante/) |
| `AdvanceAgeStage` | Moves every cell up one age level; the oldest either stay where they are or leave the population. Built from `MarkovStage`. | who enters or leaves | 12: [auerbach_kotlikoff](examples/auerbach_kotlikoff/), [conesa_krueger](examples/conesa_krueger/), [french](examples/french/), [kaplan_violante_2010](examples/kaplan_violante_2010/), [kennan_walker](examples/kennan_walker/), … |
| `BorrowingConstraintStage` | Sets V to minus infinity on "disallowed" cells, ensuring that no household will ever choose to enter the forbidden state. Leaves Λ unchanged. Built from `UtilityStage`. | — | 6: [bhutta_keys](examples/bhutta_keys/), [campbell_cocco](examples/campbell_cocco/), [diaz_luengo_prado](examples/diaz_luengo_prado/), [gertler_kiyotaki](examples/gertler_kiyotaki/), [kaplan_mitman_violante](examples/kaplan_mitman_violante/), … |
| `BuyHomeStage` | A household chooses a level of housing to own, if they are a renter. Incumbent homeowners may not adjust. Built from `ArgmaxStage`. | a discrete level (discrete) | 3: [berger_guerrieri_lorenzoni_vavra](examples/berger_guerrieri_lorenzoni_vavra/), [durable_housing](examples/durable_housing/), [jmp_fresh](examples/jmp_fresh/) |
| `SellHomeStage` | A household who currently owns housing chooses between keeping its home and selling. Built from `ArgmaxStage`. | a discrete level (discrete) | 3: [berger_guerrieri_lorenzoni_vavra](examples/berger_guerrieri_lorenzoni_vavra/), [jmp_fresh](examples/jmp_fresh/), [kaplan_mitman_violante](examples/kaplan_mitman_violante/) |
| `DefaultStage` | Each household chooses whether or not to enter a "default" state, paying a utility penalty if they do. The consequences of default are handled in subsequent stages. Built from `ArgmaxStage`. | a discrete level (discrete) | 6: [arellano_bai_zhang](examples/arellano_bai_zhang/), [arellano_default](examples/arellano_default/), [chatterjee_corbae_nakajima_rios_rull](examples/chatterjee_corbae_nakajima_rios_rull/), [default](examples/default/), [kaplan_mitman_violante](examples/kaplan_mitman_violante/), … |
| `MigrationStage` | Logit choice of a location, paying a moving cost that depends on origin and destination. Built from `LogitChoiceStage`. | a destination (logit) | 6: [bryan_morten](examples/bryan_morten/), [caliendo_dvorkin_parro](examples/caliendo_dvorkin_parro/), [jmp_fresh](examples/jmp_fresh/), [kennan_walker](examples/kennan_walker/), [spatial](examples/spatial/), … |
| `DirectedSearchStage` | Logit choice of the submarket to search in, paying a cost that depends on origin and destination. Built from `LogitChoiceStage`. | a destination (logit) | 1: [directed_search](examples/directed_search/) |
| `SectorSwitchingStage` | Logit choice of a sector or occupation, paying a switching cost that depends on origin and destination. Built from `LogitChoiceStage`. | a destination (logit) | 5: [artuc_chaudhuri_mclaren](examples/artuc_chaudhuri_mclaren/), [dix_carneiro](examples/dix_carneiro/), [dvorkin](examples/dvorkin/), [lee_wolpin](examples/lee_wolpin/), [sectoral](examples/sectoral/) |
| `LogitUtilityStage` | Logit choice over one axis in which the destination also pays a flow utility. With a log-prior utility and scale λ this is rational inattention. Built from `LogitChoiceStage ∘ UtilityStage`. | a destination (logit) | 2: [discrete_ri](examples/discrete_ri/), [galichon_salanie](examples/galichon_salanie/) |
| `ForgetfulSumStage` | Sums Λ over one axis and copies V across it, collapsing that axis to a single level. Effectively combines different subgroups differentiated by a single state variable into one. Built from `MarkovStage`. | — | 39: [attanasio](examples/attanasio/), [barro_becker](examples/barro_becker/), [becker_tomes](examples/becker_tomes/), [bhutta_keys](examples/bhutta_keys/), [burdett_mortensen](examples/burdett_mortensen/), … |
| `ReproductionStage` | Multiplies Λ by a factor, growing or shrinking the population, and leaves V unchanged. Built from `PointwiseScaleStage`. | who enters or leaves | 1: [becker_tomes](examples/becker_tomes/) |
| `RetentionStage` | Each cell pays a convex cost to keep a share of its mass in place instead of moving by an exit transition. Built from `MixingStage`. | a probability (hazard) | 3: [ehrlich_becker](examples/ehrlich_becker/), [insurance](examples/insurance/), [longevity_effort](examples/longevity_effort/) |
| `SearchMatchingStage` | Employed households separate at an exogenous rate and unemployed households choose a job-finding probability. The cost of search falls as market tightness rises. Built from `MarkovStage ∘ MixingStage`. | a probability (hazard) | 5: [endogenous_separations](examples/endogenous_separations/), [pissarides](examples/pissarides/), [search_matching](examples/search_matching/), [shavell_weiss](examples/shavell_weiss/), [skill_depreciation](examples/skill_depreciation/) |
| `ExogenousExit` | A given share of each household exogenously exits. The value of existing households is given by a bequest utility function specified by the user. Built from `MarkovStage ∘ UtilityStage ∘ MarkovStage`. | none | 16: [campbell_cocco](examples/campbell_cocco/), [campbell_viceira](examples/campbell_viceira/), [cooley_quadrini](examples/cooley_quadrini/), [de_nardi_bequests](examples/de_nardi_bequests/), [de_nardi_french_jones](examples/de_nardi_french_jones/), … |
| `EndogenousExit` | Each household leaves the population when its bequest value exceeds its continuation value. Built from `ArgmaxStage ∘ UtilityStage ∘ MarkovStage`. | exit | 4: [clementi_palazzo](examples/clementi_palazzo/), [cooley_quadrini](examples/cooley_quadrini/), [hopenhayn](examples/hopenhayn/), [hopenhayn_rogerson](examples/hopenhayn_rogerson/) |
| `LogitEndogenousExit` | Endogenous exit, but each household first draws an idiosyncratic preference shock over exiting and staying. Built from `LogitChoiceStage ∘ UtilityStage ∘ MarkovStage`. | exit | — |

## Opposites

| Stage | Its opposite |
|---|---|
| `LogitChoiceStage` (ε>0) | `LogitChoiceStage` (ε<0), which operates as a softmin rather than softmax, as in robustness or the multiplier preferences of Hansen and Sargent. |
| `EntryStage` | `ExogenousExit`, `EndogenousExit`, `LogitEndogenousExit` |
| `RetentionStage` | `SearchMatchingStage` |

## Firm stages

This section briefly describes how "household" stages can be
used to represent stages in the problem of another sort
of atomistic agent: a firm.

| Stage | Firm interpretation |
|---|---|
| `MarkovStage` | A productivity, demand or cost shock. |
| `ArgmaxStage` | Lumpy adjustment of capital, labor, a price or inventory at a fixed cost. |
| `LogitChoiceStage` | A replacement or adjustment choice with smoothing into an adjustment probability. Or firm relocation decisions. |
| `MeanPreservingSpreadStage` | How precisely the firm tracks its own conditions (firm rational inattention). |
| `GaussianLoadingStage` | How much risk a firm takes on. |
| `UtilityStage` | Period profit. |
| `EntryStage` | Firm entry. |
| `ConsumptionSavingsStage` | Paying out net worth as dividends and retaining/investing the rest. |
| `WealthChangeStage` | Depreciation or another deterministic change in a stock. |
| `BorrowingConstraintStage` | A collateral constraint on capital or debt. |
| `DefaultStage` | Default on the firm's debt. |
| `RetentionStage` | Paying to keep a worker or customer from leaving. |
| `ExogenousExit` | Exit at an exogenous rate, receiving the scrap value. |
| `EndogenousExit` | Exit when the continuation value falls below the scrap value. |
| `LogitEndogenousExit` | Exit with a smoothed probability against the scrap value. |
