###########################################################################
# Galichon and Salanié (2022) — one side of a matching market with transfers #
###########################################################################

# Men of type x and women of type y meet in a frictionless marriage market with transferable
# utility. A couple (x, y) produces a joint surplus Φ[x, y], split by an equilibrium transfer
# into the man's systematic utility U[x, y] and the woman's V[x, y] = Φ[x, y] − U[x, y]. Each
# man then chooses a partner type, or to stay single, maximising U[x, y] + σ_m·ε_y over the
# options, with ε a vector of type-I extreme-value tastes; each woman does the same with V
# and her own scale σ_w. This separable logit is the leading case of the paper, Choo and
# Siow's model with a scale on each side, and the problem of one side is the block here:
#
#     DrawType ∘ ChoosePartner ∘ NoFuture
#
#   DrawType      — `MarkovStage` on `:own`: a fresh agent's type, drawn from the side's
#                   type distribution, so the stationary population is that side's margin.
#   ChoosePartner — `LogitUtilityStage` on `:partner`: the logit over single (0) and the
#                   other side's types, paying U[own, partner] read from `env`. Its value is
#                   the paper's G_x(U) = σ·log(1 + Σ_y exp(U[x, y]/σ)), its mass the side's
#                   demand for each kind of match.
#   NoFuture      — `TimeDiscountingStage(0)`: the market is one-shot.
#
# The same block serves both sides; a woman's `env.U` is the transpose of V. The transfers
# that make the two sides' demands for each pair agree are the equilibrium, and the caller's:
# `steady_state.jl` finds them by descending the dual of the social surplus.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct GalichonSalanieParams
    n   :: Vector{Float64} = [1.0, 0.8, 0.6]            # mass of men of each type
    m   :: Vector{Float64} = [0.9, 0.9, 0.7]            # mass of women of each type
    σ_m :: Float64 = 1.0                                # scale of men's taste shocks
    σ_w :: Float64 = 1.0                                # scale of women's taste shocks
    φ₀  :: Float64 = -1.0                               # joint surplus of the lowest types
    φ₁  :: Float64 = 0.25                               # surplus added per type step of either partner
    λ   :: Float64 = 0.5                                # complementarity of the partners' types
end

Base.Broadcast.broadcastable(p::GalichonSalanieParams) = Ref(p)

const gs_params = GalichonSalanieParams()

"""
The joint surplus Φ[x, y] = φ₀ + φ₁·(x + y − 2) + λ·(x − x̄)(y − ȳ), x̄ and ȳ the
middle types; supermodular when λ > 0, so the market sorts positively.
"""
function joint_surplus(p = gs_params)
    x, y = collect(1:length(p.n)), collect(1:length(p.m))'
    x̄, ȳ = (length(p.n) + 1) / 2, (length(p.m) + 1) / 2
    return @. p.φ₀ + p.φ₁ * (x + y - 2) + p.λ * (x - x̄) * (y - ȳ)
end


# One side's primitives (plain data) #
#------------------------------------#

"The type masses, the partner types' count and the taste scale of `side` (`:men` or `:women`)."
side_primitives(p, side) =
    side === :men ? (; masses=p.n, n_partner=length(p.m), σ=p.σ_m) :
                    (; masses=p.m, n_partner=length(p.n), σ=p.σ_w)


# Household chain assembly #
#--------------------------#

"""
Build one side's block `DrawType ∘ ChoosePartner ∘ NoFuture` over `(own, partner)`,
partner 0 being single. The side's systematic utility of each match, own type by partner type,
is read from `env.U`.
"""
function galichon_salanie_household(p = gs_params; side=:men)
    (; masses, n_partner, σ) = side_primitives(p, side)
    layout = GriddedLayout(:own => Discrete(collect(1:length(masses))),
                           :partner => Discrete(collect(0:n_partner)))
    match_utility(own, partner, U) = partner == 0 ? 0.0 : U[own, partner]

    draw_type = MarkovStage(layout; axis=:own, transition_matrix=repeat(masses ./ sum(masses), 1, length(masses)))
    choose    = LogitUtilityStage(layout; axis=:partner, cost_matrix=zeros(n_partner + 1, n_partner + 1),
                                  utility=(; own, partner, env) -> match_utility(own, partner, env.U), ε=σ)
    no_future = TimeDiscountingStage(layout; β=0.0)
    return draw_type ∘ choose ∘ no_future
end
