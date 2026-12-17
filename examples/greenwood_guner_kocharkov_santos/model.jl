#######################################################################
# Assortative mating and household income (Greenwood et al. 2014)     #
#######################################################################

# Greenwood, Guner, Kocharkov and Santos (2014, AER P&P) measure, on Census
# data, how much more unequal household income is under the observed matching
# of spouses than under random matching. The paper is an accounting exercise
# with no household problem. This block is an illustrative structural model
# with its own primitives, built to produce a matching to run that comparison
# on: a person carries wealth, their own education and their marital state,
# and each period runs, in time order,
#
#     earn ∘ save ∘ dissolve ∘ choose
#
#   earn     — `WealthChangeStage`: household income, own wage plus the
#              partner's wage, per adult-equivalent, lands on wealth.
#   save     — `ConsumptionSavingsStage` on the wealth grid (discounts by β).
#   dissolve — `MarkovStage` on `:marital`: a marriage ends with hazard δ.
#   choose   — `LogitChoiceStage` on `:marital`: a single picks a partner's
#              education (or stays single). A type-e person marrying type k
#              pays τ[e, k] from `env` less an assortative payoff
#              λ·(1 − |e − k|/2); married people are pinned.
#
# The marriage market is the caller's: `steady_state.jl` sets τ[e, k] = c +
# t[e, k] with t antisymmetric (a transfer between the spouses of an (e, k)
# match) and adjusts t until type-e people marrying type k are as many as
# type-k people marrying type e, and c until the married share is on target.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct GGKSParams
    β :: Float64 = 0.95                      # patience
    σ :: Float64 = 1.0                       # CRRA curvature (log utility)
    r :: Float64 = 0.03                      # return on wealth (fixed price)
    δ :: Float64 = 0.10                      # hazard a marriage ends
    ε :: Float64 = 1.0                       # Gumbel scale of the partner choice
    λ :: Float64 = 1.5                       # strength of the preference for a like-educated partner
    w :: Vector{Float64} = [1.0, 1.5, 2.3]   # wage by education: high school, college, postgraduate
    married_target :: Float64 = 0.6          # married share the caller's market clears at
    N_w   :: Int     = 60
    w_max :: Float64 = 30.0
end

Base.Broadcast.broadcastable(p::GGKSParams) = Ref(p)

const params = GGKSParams()

n_edu(p = params) = length(p.w)


# Plain primitives: income and the partner-choice cost #
#------------------------------------------------------#

"""
Household income of a person of education `edu` in marital state `marital`
(`0` single, `k` married to a type-`k` partner): own wage, plus the partner's.
"""
household_income(edu, marital, p = params) =
    p.w[edu] + (marital == 0 ? 0.0 : p.w[marital])

"Adult-equivalent income: household income over the square root of household size."
equivalised_income(edu, marital, p = params) =
    household_income(edu, marital, p) / sqrt(marital == 0 ? 1 : 2)

"One-off match payoff of a type-`e` person marrying a type-`k` partner: `λ` for a like match, falling with the education gap."
assortative_payoff(e, k, p = params) = p.λ * (1 - abs(e - k) / 2)

"""
The partner-choice cost `C[dest, origin]` over marital states `0…K` for a
person of education `edu`. A single (origin `0`) stays single free and
marries type `k` at `τ[edu, k] − assortative_payoff(edu, k)`; a married person
stays put free and is barred from every other state.
"""
function partner_cost_matrix(edu, τ, p = params)
    K = n_edu(p)
    C = fill(Inf, K + 1, K + 1)
    C[1, 1] = 0.0
    for k in 1:K
        C[k + 1, 1]     = τ[edu, k] - assortative_payoff(edu, k, p)
        C[k + 1, k + 1] = 0.0
    end
    return C
end

"The column-stochastic dissolution matrix `T[to, from]` over marital states `0…K`: a marriage ends with probability δ."
function dissolution_matrix(p = params)
    K = n_edu(p)
    T = zeros(K + 1, K + 1)
    T[1, 1] = 1.0
    for k in 1:K
        T[1, k + 1]     = p.δ
        T[k + 1, k + 1] = 1 - p.δ
    end
    return T
end


# Household chain #
#-----------------#

"""
The individual's block `earn ∘ save ∘ dissolve ∘ choose` over
`(wealth, edu, marital)`, reading the match costs `τ[e, k]` from `env`.
Moments at the end (after the partner choice): mean wealth, the married share,
and the mass by `(edu, marital)`.
"""
function ggks_household(p = params)
    K = n_edu(p)
    layout = GriddedLayout(
        :wealth  => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
        :edu     => Discrete(collect(1:K)),
        :marital => Discrete(collect(0:K)),
    )

    earn = WealthChangeStage(layout;
        wealth_post = (; wealth, edu, marital) ->
            (1 + p.r) * wealth + equivalised_income(edu, marital, p))
    save = ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)))
    dissolve = MarkovStage(layout; axis = :marital, transition_matrix = dissolution_matrix(p))
    choose = LogitChoiceStage(layout; axis = :marital, ε = p.ε,
        cost_matrix = (; edu, env) -> partner_cost_matrix(edu, env.τ, p))

    hh = earn ∘ save ∘ dissolve ∘ choose
    return with_moments(hh;
        K_supplied    = at_end(:wealth),
        married_share = at_end((; marital) -> marital == 0 ? 0.0 : 1.0),
        joint_mass    = at_end(1.0; by = (:edu, :marital)))
end

"The env the block reads: the match costs `τ[e, k]`, own education by partner education."
ggks_env(τ) = (; τ)
