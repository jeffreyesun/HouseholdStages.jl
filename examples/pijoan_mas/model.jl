#######################################################################
# Pijoan-Mas (2006) — precautionary saving and working hours          #
#######################################################################

# An Aiyagari economy in which the household chooses hours and saving under uninsurable
# productivity risk, with preferences separable in consumption and hours,
#
#     u(c) − v(h),   u(c) = c^{1−σ}/(1−σ),   v(h) = ψ·h^{1+1/φ}/(1+1/φ).
#
# The hours first-order condition v′(h) = w·ε·u′(c) ties hours to consumption, and so to wealth:
# wealthier households work less, and a household short of wealth works more when hit by a bad
# draw, so hours insure as well as savings. Hours are a choice axis beside saving:
#
#   IncomeShock ∘ ChooseHours ∘ Budget ∘ ConsumptionSavings
#
# `ChooseHours` picks hours from a grid, its reward −v(h) the same from every origin, and the
# savings stage behind it values each choice; `Budget` reads the chosen hours. The capital-labour
# ratio that clears both factor markets is found by the outer loop in steady_state.jl.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct PijoanMasParams
    β :: Float64 = 0.945
    σ :: Float64 = 1.5                             # CRRA over consumption
    φ :: Float64 = 0.5                             # Frisch elasticity at constant marginal utility
    ψ :: Float64 = 20.0                            # hours-disutility scale
    α :: Float64 = 0.36
    δ :: Float64 = 0.08
    y_grid :: Vector{Float64} = [0.5, 1.0, 1.5]   # labour productivity ε
    P_y    :: Matrix{Float64} = [0.80 0.15 0.05;
                                 0.10 0.80 0.10;
                                 0.05 0.15 0.80]
    hours  :: Vector{Float64} = collect(range(0.05, 0.65; length = 13))
    N_w    :: Int     = 100
    w_max  :: Float64 = 40.0
end

Base.Broadcast.broadcastable(p::PijoanMasParams) = Ref(p)

const pijoan_mas_params = PijoanMasParams()

"Disutility of hours `h`."
hours_disutility(h, p) = p.ψ * h^(1 + 1 / p.φ) / (1 + 1 / p.φ)


# Household block #
#-----------------#

"""
The Pijoan-Mas household block. Moments: capital `∫ wealth`, effective labour `∫ ε·h`, hours, and,
at the end of the hours choice, hours and mass by the wealth the choice is made on and productivity,
from which the hours gradients are read.
"""
function pijoan_mas_household(p = pijoan_mas_params)
    n_h    = length(p.hours)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :income => Discrete(p.y_grid),
        :hours  => Discrete(p.hours),
    )

    shock   = MarkovStage(layout; axis = :income, transition_matrix = p.P_y')
    choose  = ArgmaxStage(layout; axis = :hours,
        reward = repeat([-hours_disutility(h, p) for h in p.hours], 1, n_h))   # −v(h′), the same from every origin
    choose  = with_moments(choose;
        hours_by_state = at_end(:hours; by = (:wealth, :income)),
        mass_by_state  = at_end(1.0; by = (:wealth, :income)))
    budget  = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, income, hours, env) -> (1 + env.r) * wealth + env.w * income * hours)
    savings = ConsumptionSavingsStage(layout; β = p.β, axis = :wealth, utility = (; c) -> u_crra(c, Val(p.σ)))

    hh = shock ∘ choose ∘ budget ∘ savings
    return with_moments(hh;
        K_supplied     = at_end(:wealth),
        L_supplied     = at_end((; income, hours) -> income * hours),
        total_hours    = at_end(:hours),
        mass           = at_end(1.0))
end


# Production prices #
#-------------------#

"Cobb-Douglas factor prices at capital-labour ratio `κ`: `r = α·κ^{α−1} − δ`, `w = (1−α)·κ^α`."
pijoan_mas_prices(κ, p = pijoan_mas_params) = (; r = p.α * κ^(p.α - 1) - p.δ, w = (1 - p.α) * κ^p.α)
