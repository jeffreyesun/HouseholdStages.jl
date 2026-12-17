##########################################################################
# Artuç, Chaudhuri and McLaren (2010) — sectoral mobility after a shock   #
##########################################################################

# A risk-neutral worker who does not save earns its sector's wage, then draws an
# idiosyncratic (Gumbel) taste for each sector and chooses where to work next period,
# paying a common switching cost to leave its sector. The within-period problem, in
# time order:
#
#     Earn ∘ Switch ∘ Discount
#
#   Earn     — `UtilityStage`: the wage of the current sector, read from `env`.
#   Switch   — `SectorSwitchingStage` on `:sector`: logit choice of next period's sector
#              at Gumbel scale ν, paying C to move to any other sector.
#   Discount — `TimeDiscountingStage(β)`: the next-period value the choice compares.
#
# Backward this is ACM's Bellman equation
#     U[i] = w[i] + ν·log Σ_j exp((β·U[j] − C[j, i]) / ν).
# Sector wages, and the trade shock that moves them, are the caller's: `steady_state.jl`
# solves at fixed wages and follows the labor reallocation along a path after a permanent
# fall in the manufacturing wage.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct ACMParams
    β :: Float64 = 0.97                         # annual discount factor
    sectors :: Vector{Symbol} = [:ag, :mfg, :svc]
    w       :: Vector{Float64} = [1.0, 1.0, 1.0]     # wages before the shock
    w_shock :: Vector{Float64} = [1.0, 0.9, 1.0]     # wages after a 10% fall in manufacturing
    C :: Float64 = 6.0                          # switching cost, in annual wages
    ν :: Float64 = 1.9                          # Gumbel scale of the taste shocks, in annual wages
end

Base.Broadcast.broadcastable(p::ACMParams) = Ref(p)

const acm_params = ACMParams()


# Switching-cost matrix (plain data) #
#------------------------------------#

"The `[destination, origin]` switching cost: zero to stay, `C` to move anywhere else."
switching_cost_matrix(p = acm_params) =
    [i == j ? 0.0 : p.C for j in eachindex(p.sectors), i in eachindex(p.sectors)]


# Household chain assembly #
#--------------------------#

"""
Build the ACM worker block `Earn ∘ Switch ∘ Discount` over `:sector`, with each sector's
employment share attached at the start of the period and the mass in each sector after the
switching choice as `chosen_sector`.
"""
function acm_household(p = acm_params)
    layout = GriddedLayout(:sector => Discrete(p.sectors))

    earn = UtilityStage(layout;
        utility = (; sector, env) -> env.w[findfirst(==(sector), p.sectors)],
    )
    switch = with_moments(
        SectorSwitchingStage(layout;
            switching_cost = switching_cost_matrix(p),
            ε              = p.ν,
        );
        chosen_sector = at_end(1.0; by = :sector),
    )
    discount = TimeDiscountingStage(layout; β = p.β)

    hh = earn ∘ switch ∘ discount
    share(s) = (; sector) -> sector == s ? 1.0 : 0.0
    return moments_at_start(hh; L_ag = share(:ag), L_mfg = share(:mfg), L_svc = share(:svc))
end


# Env builder (plain function) #
#------------------------------#

"The env consumed by the chain: the sector wage vector."
acm_env(w) = (; w)
