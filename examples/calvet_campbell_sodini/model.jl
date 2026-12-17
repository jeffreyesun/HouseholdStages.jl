###############################################################################
# Calvet, Campbell and Sodini (2009) — partial rebalancing of the risky share #
###############################################################################

# A household holds its savings in a riskless and a risky asset and carries its risky share `s` as
# a state. Returns move wealth and, passively, the share: after a good return the risky asset is a
# larger part of the portfolio. Each period the household picks a target share and the probability
# `θ` with which it rebalances to the target this period, at a convex cost `κ·(1 + w)^(1−σ)·θ²/2`
# that scales with wealth as the value function does; with probability `1 − θ` it holds the drifted
# share. Rebalancing is therefore partial on average, and shares drift with realised returns, as
# Calvet, Campbell and Sodini find in Swedish household portfolios.
#
# Household block, in time order:
#
#   ReturnShock ∘ IncomeShock ∘ Returns ∘ Drift ∘ ChooseTarget ∘ Rebalance ∘ Forget ∘ ConsumptionSavings
#
# The target rides its own `:target` axis so that `Rebalance` can move the share to it.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct CCSParams
    β   :: Float64 = 0.97
    σ   :: Float64 = 5.0
    κ   :: Float64 = 1500.0                       # rebalancing cost κ·(1 + w)^(1−σ)·θ²/2 utils: scales with wealth as V does
    R_f :: Float64 = 1.02
    R_risky :: Vector{Float64} = [0.85, 1.25]     # iid, equally likely: mean 1.05
    y_grid  :: Vector{Float64} = [0.6, 1.4]
    P_y     :: Matrix{Float64} = [0.9 0.1; 0.1 0.9]
    s_grid  :: Vector{Float64} = collect(range(0.0, 1.0; length = 11))
    N_w   :: Int     = 50
    w_max :: Float64 = 40.0
end

Base.Broadcast.broadcastable(p::CCSParams) = Ref(p)

const ccs_params = CCSParams()

"Gross portfolio return at share `s` and risky return `R`."
gross(s, R, p) = p.R_f + s * (R - p.R_f)


# Household chain assembly #
#--------------------------#

"""
Build the partial-rebalancing block. The rebalancing stage carries wealth-weighted moments of what
enters it: by risky return, the drifted share and the target; overall, the rebalancing probability,
the gap `|target − share|` and the part of the gap closed. The block carries the wealth-weighted mean
and second moment of the share at the end.
"""
function ccs_household(p = ccs_params)
    base = (:wealth => GriddedContinuous(0.0, p.w_max, p.N_w; spacing = :log),
            :share  => GriddedContinuous(p.s_grid),
            :income => Discrete(p.y_grid),
            :ret    => Discrete(p.R_risky))
    layout = GriddedLayout(base..., :target => Discrete(p.s_grid[1:1]))
    full   = GriddedLayout(base..., :target => Discrete(p.s_grid))
    iid    = fill(0.5, 2, 2)

    shock_R = MarkovStage(layout; axis = :ret,    transition_matrix = iid)
    shock_y = MarkovStage(layout; axis = :income, transition_matrix = p.P_y')
    returns = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, share, ret, income) -> wealth * gross(share, ret, p) + income)
    drift   = WealthChangeStage(layout; axis = :share,
        wealth_post = (; share, ret) -> share * ret / gross(share, ret, p))
    choose  = ArgmaxStage(layout, full; axis = :target,                     # ties go to the share held
        reward = (; before, after, share) -> after == share ? 0.0 : -1e-9)
    gap(; share, target) = abs(target - share)
    rebal   = with_moments(
        MixingStage(full; axis = :share, cost_scale = (; wealth) -> p.κ * (1 + wealth)^(1 - p.σ),
            K_A = (; before, after, target) -> after == target ? 1.0 : 0.0,     # move to the target
            K_B = (; before, after) -> after == before ? 1.0 : 0.0);           # hold the drifted share
        wealth_in  = at_start(:wealth; by = :ret),
        share_in   = at_start((; wealth, share)  -> wealth * share;  by = :ret),
        target_in  = at_start((; wealth, target) -> wealth * target; by = :ret),
        gap_total  = at_start((; wealth, share, target) -> wealth * gap(; share, target)),
        moved      = at_start((; wealth, share, target, cell) -> wealth * cell.θstar * gap(; share, target)),
        θ_total    = at_start((; wealth, cell) -> wealth * cell.θstar))
    forget  = ForgetfulSumStage(full; axis = :target)
    savings = ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)))

    hh = shock_R ∘ shock_y ∘ returns ∘ drift ∘ choose ∘ rebal ∘ forget ∘ savings
    return moments_at_end(hh;
        mean_wealth = :wealth,
        share_w     = (; wealth, share) -> wealth * share,
        share²_w    = (; wealth, share) -> wealth * share^2)
end
