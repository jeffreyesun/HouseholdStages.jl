###################################################################
# Gaussian / variance rational inattention — savings + attention   #
###################################################################

# An incomplete-markets savings household that ALSO chooses how precisely it
# tracks its next-period wealth, at an information cost — the Sims (2003)
# Gaussian rational-inattention reading. The within-period problem is FOUR
# existing library stages, in time order, with no bespoke household stage:
#
#     IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘ Attention
#
# `IncomeShock`        — `MarkovStage` on the income axis.
# `Receipt`            — `IncomeStage` `b ↦ (1+r) b + w·y`.
# `ConsumptionSavings` — `ConsumptionSavingsStage` picks next-period
#                        wealth `b'` on the wealth grid; `c = b_in − b'`.
# `Attention`          — `MeanPreservingSpreadStage` picks the sd
#                        `θ ∈ (0, θ_max]` of a Gaussian mean-preserving spread
#                        of `b'` (clamped to the grid): the noise in where the
#                        household's savings land.
#
# The information cost is the Shannon mutual information of a Gaussian
# signal, `λ·log(θ_max/θ)`: tracking wealth to within sd θ, against a prior
# sd θ_max, costs λ per nat. Perfect attention (θ → 0) costs without bound
# and no attention (θ = θ_max) is free, so θ* rises with λ. A household
# trades the loss from noise, which grows with the curvature of its
# continuation value, against that cost.
#
# Noise that would carry wealth below the borrowing constraint is floored at
# it, so near the constraint dispersion is partly a free put: at small λ the
# poorest choose more noise than the middle of the wealth grid, and the floor
# adds to the wealth households carry beyond what they chose to save. A small
# prior sd keeps that addition small; the driver reports it.
#
# Returns are exogenous (partial equilibrium): there is no market to clear,
# so the "outer loop" is a single `solve_steady_state_given_env!`. The
# borrowing constraint (`b' ≥ 0`, the grid floor) plus impatience
# (`β·(1+r) < 1`) deliver a stationary wealth distribution.
#
# Literature: Sims (2003, JME) "Implications of Rational Inattention".

using HouseholdStages


# Parameters #
#------------#

@kwdef struct RationalInattentionParams
    β :: Float64       = 0.95
    σ :: Float64       = 3.0                       # CRRA (concavity drives the attention choice)
    r :: Float64       = 0.03                      # exogenous net return on wealth
    w :: Float64       = 1.0                       # wage (income scale)
    λ :: Float64       = 1e-4                      # information cost per nat
    y_grid :: Vector{Float64} = [0.6, 1.0, 1.4]
    P_y    :: Matrix{Float64} = [0.7 0.2 0.1;
                                 0.2 0.6 0.2;
                                 0.1 0.2 0.7]
    θ_max :: Float64   = 0.1                       # prior sd of wealth: no attention at all
    N_w   :: Int       = 80
    w_min :: Float64   = 0.0
    w_max :: Float64   = 8.0
end

Base.Broadcast.broadcastable(p::RationalInattentionParams) = Ref(p)

const rational_inattention_params = RationalInattentionParams()

# CRRA felicity `u_crra` is provided by HouseholdStages.


# Household chain assembly #
#--------------------------#

"""
Build the variance-RI household block `IncomeShock ∘ Receipt ∘ ConsumptionSavings ∘ Attention`,
with `mean_wealth = ∫ wealth dΛ` and the wealth households meant to carry attached, and the seated
attention policy θ* tabulated as the `dispersion` policy. Four existing stages, no bespoke household
stage: the `Attention` leaf is a `MeanPreservingSpreadStage` choosing the sd θ ∈ (0, θ_max] of the
noise in next-period wealth at the mutual-information cost `λ·log(θ_max/θ)`.
"""
function rational_inattention_household(p = rational_inattention_params)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log),
        :income => Discrete(p.y_grid),
    )

    shock   = MarkovStage(layout; axis = :income, transition_matrix = p.P_y')
    receipt = IncomeStage(layout)               # (1+r)·wealth + w·income, the standard receipt
    savings = ConsumptionSavingsStage(layout;   # defaults: (; axis = :wealth)
        β       = p.β,
        utility = (; c) -> u_crra(c, Val(p.σ)))
    attention = MeanPreservingSpreadStage(layout; axis = :wealth, θ_max = p.θ_max,
        cost = (θ; env) -> env.λ * log(p.θ_max / θ))
    attention = with_moments(attention;
        intended_wealth = at_start(:wealth),
        dispersion      = policy((; cell) -> cell.θstar))

    hh = shock ∘ receipt ∘ savings ∘ attention
    return moments_at_end(hh; mean_wealth = :wealth)
end
