####################################################################
# Maćkowiak–Wiederholt (2009, 2015) — single-margin attention       #
####################################################################

# A savings household that allocates FINITE ATTENTION to its idiosyncratic
# state while an AGGREGATE condition evolves exogenously — the single-margin
# reading of Maćkowiak & Wiederholt (2009, AER; 2015, REStud), "Optimal Sticky
# Prices under Rational Inattention" / "Business Cycle Dynamics under Rational
# Inattention". The whole within-period problem is FIVE existing library
# stages, in time order, with **no bespoke household stage rolled here** —
#
#     AggShock ∘ IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘ Attention
#
# `AggShock`           — `MarkovStage` on the AGGREGATE axis `:z`: an economy-
#                        wide productivity state evolving on its own Markov
#                        chain. In this single-margin version the agent does
#                        NOT buy precision about `z`; it is the exogenous
#                        aggregate condition the MW agent could (in the full
#                        model) choose to attend to.
# `IncomeShock`        — `MarkovStage` on the idiosyncratic `:income` axis.
# `Receipt`            — `WealthChangeStage` `b ↦ (1+r)·b + w·z·y`: the
#                        aggregate `z` scales the wage, so good aggregate times
#                        raise everyone's labor income (the channel through
#                        which the aggregate condition matters).
# `ConsumptionSavings` — `ConsumptionSavingsStage` picks next wealth `b'`;
#                        `c = b_in − b'`, CRRA.
# `Attention`          — `MeanPreservingSpreadStage` on `:wealth` picks the
#                        sd `θ ∈ (0, θ_max]` of a Gaussian mean-preserving
#                        spread of `b'` (clamped): the noise in where the
#                        household's savings land. This is the agent's ONE
#                        attention margin — precision about its own
#                        (idiosyncratic) carried wealth state.
#
# The information cost is the Shannon mutual information of a Gaussian
# signal, `λ·log(θ_max/θ)`: tracking wealth to within sd θ, against a prior
# sd θ_max, costs λ per nat. Perfect attention (θ → 0) costs without bound
# and no attention (θ = θ_max) is free, so θ* rises with λ.
#
# What is faithful, and what is the gap. The MW mechanism is the ALLOCATION of
# a finite attention capacity across MULTIPLE signals — aggregate vs
# idiosyncratic — coupling their precisions through ONE budget constraint.
# That coupled multi-signal budget is a gap recorded in STAGES.md (a shared
# attention budget): a single Shannon constraint over several precisions is not
# one univariate stage, because each per-axis `MeanPreservingSpreadStage`
# optimises its own θ independently — there is no shared-budget coupler in the
# per-axis vocabulary. What IS faithful, and what this example builds,
# is the SINGLE-MARGIN household: one attention choice (here, to the
# idiosyncratic wealth state) priced at its mutual information, with the
# aggregate condition entering exogenously. θ* rising with λ is the genuine
# MW comparative static, just on one margin.
#
# A household trades the loss from noise, which grows with the curvature of
# its continuation value, against the information cost. Noise that would
# carry wealth below the borrowing constraint is floored at it, so near the
# constraint dispersion is partly a free put: at small λ the poorest choose
# more noise than the middle of the wealth grid, and the floor adds to the
# wealth households carry beyond what they chose to save. A small prior sd
# keeps that addition small; the driver reports it.
#
# Returns are exogenous (partial equilibrium): no market to clear, so the outer
# loop is a single `solve_steady_state_given_env!`. The borrowing constraint
# (`b' ≥ 0`) plus impatience (`β·(1+r) < 1`) deliver a stationary distribution.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct MWParams
    β :: Float64       = 0.95
    σ :: Float64       = 3.0                       # CRRA (concavity drives the attention choice)
    r :: Float64       = 0.03                      # exogenous net return on wealth
    w :: Float64       = 1.0                       # wage scale (multiplied by the aggregate z)
    λ :: Float64       = 1e-4                      # information cost per nat
    # Idiosyncratic income.
    y_grid :: Vector{Float64} = [0.6, 1.0, 1.4]
    P_y    :: Matrix{Float64} = [0.7 0.2 0.1;
                                 0.2 0.6 0.2;
                                 0.1 0.2 0.7]
    # Aggregate productivity z (the MW "aggregate condition") — a two-state
    # chain scaling the wage. Persistent, mean ≈ 1.
    z_grid :: Vector{Float64} = [0.95, 1.05]
    P_z    :: Matrix{Float64} = [0.8 0.2;
                                 0.2 0.8]
    # Attention margin (Gaussian mean-preserving spread of next wealth).
    θ_max :: Float64   = 0.1                       # prior sd of wealth: no attention at all
    N_w   :: Int       = 80
    w_min :: Float64   = 0.0
    w_max :: Float64   = 8.0
end

Base.Broadcast.broadcastable(p::MWParams) = Ref(p)

const mw_params = MWParams()

# CRRA felicity `u_crra` is provided by HouseholdStages.


# Household chain assembly #
#--------------------------#

"""
Build the single-margin Maćkowiak–Wiederholt household block
`AggShock ∘ IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘ Attention`, with
`mean_wealth = ∫ wealth dΛ` and the wealth households meant to carry attached.
Five existing stages, no bespoke household stage: an aggregate `:z`
`MarkovStage`, an idiosyncratic `:income` `MarkovStage`, the receipt (aggregate
`z` scaling the wage), the savings spine, and the `Attention` leaf — a
`MeanPreservingSpreadStage` choosing the sd θ ∈ (0, θ_max] of the noise in
next-period wealth at the mutual-information cost `λ·log(θ_max/θ)`.
"""
function mw_household(p = mw_params)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log),
        :income => Discrete(p.y_grid),
        :z      => Discrete(p.z_grid),
    )

    aggshock = MarkovStage(layout; axis = :z, transition_matrix = p.P_z')
    incshock = MarkovStage(layout; axis = :income, transition_matrix = p.P_y')
    # Aggregate z scales the wage: good aggregate times raise labor income.
    receipt  = WealthChangeStage(layout;          # defaults: (; axis = :wealth)
        wealth_post = (; wealth, income, z, env) -> (1 + env.r) * wealth + env.w * z * income)
    savings  = ConsumptionSavingsStage(layout;    # defaults: (; axis = :wealth)
        β       = p.β,
        utility = (; c) -> u_crra(c, Val(p.σ)))
    attention = with_moments(MeanPreservingSpreadStage(layout; axis = :wealth, θ_max = p.θ_max,
        cost = (θ; env) -> env.λ * log(p.θ_max / θ));
        intended_wealth = at_start(:wealth),
        θstar           = policy((; cell) -> cell.θstar))

    hh = aggshock ∘ incshock ∘ receipt ∘ savings ∘ attention
    return moments_at_end(hh; mean_wealth = :wealth)
end
