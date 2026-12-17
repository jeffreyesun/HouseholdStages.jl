###############################################################
# Cash-in-Advance (Clower 1967 / Lucas–Stokey 1987)           #
###############################################################
#
# A heterogeneous-agent cash-in-advance model. Money is the SINGLE asset
# carried between periods, and consumption is capped by the real value of
# the money the household carried IN:
#
#     c ≤ m / P.
#
# The within-period BLOCK is the Aiyagari spine — three EXISTING exported
# stages, no bespoke stage:
#
#     IncomeShock ∘ IncomeReceipt ∘ (ContinuousArgmaxStage ∘ TimeDiscountingStage)
#
# (`MarkovStage(:income) ∘ IncomeStage ∘` the consumption-savings choice written as a
# pairwise reward on its two grids.) The CIA constraint is imposed INSIDE the
# savings argmax's pairwise reward by masking infeasible consumption with `-Inf`:
#
#     reward = (; before, after, income, env) -> (c = before − after; c > m/env.P ? -Inf : u_crra(c, σ))
#
# `before` is cash on hand after receipt (the savings-axis start coordinate),
# `(1+r)·m + w·y`, so the money carried in is `m = (before − w·y)/(1+r)` and
# `m / env.P` its real value: income received this period is spent next
# period, and the mask enforces the Clower constraint exactly. Returning `-Inf` from the reward is the same
# masking mechanism the consumption-savings payoff uses internally for `c ≤ 0`, and it lives
# inside the argmax (unlike a standalone constraint on STATES, which would
# break the VFI metric) — so the constraint composes cleanly with no new
# stage and no second axis.
#
# Partial equilibrium: real return `r`, wage `w`, price level `P` all fixed
# and exogenous; one `solve_steady_state_given_env!`. Stationarity: `r < 1/β − 1`.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct CIAParams
    β :: Float64 = 0.96
    σ :: Float64 = 2.0                   # CRRA on consumption
    r :: Float64 = 0.02                  # FIXED real return on money, < 1/β − 1 ≈ 0.0417
    w :: Float64 = 1.0                   # FIXED wage (scales the endowment)
    P :: Float64 = 1.0                   # FIXED price level (real money = m/P)
    # Three-state idiosyncratic income process (persistent, mean ≈ 1).
    y_grid :: Vector{Float64} = [0.5, 1.0, 1.5]
    P_y    :: Matrix{Float64} = [0.75 0.20 0.05;
                                 0.15 0.70 0.15;
                                 0.05 0.20 0.75]
    N_m   :: Int     = 400               # money grid points
    m_min :: Float64 = 0.5               # = w·minimum(y_grid): c ≤ m leaves at least this period's income
    m_max :: Float64 = 120.0
end

Base.Broadcast.broadcastable(p::CIAParams) = Ref(p)

const cia_params = CIAParams()


# Household chain assembly #
#--------------------------#

"""
Build the moment-attached cash-in-advance household block
`IncomeShock ∘ IncomeReceipt ∘ (ContinuousArgmaxStage ∘ TimeDiscountingStage)`. Money is the
`:wealth` axis; the CIA constraint `c ≤ m/P` on the money `m` carried in is imposed by the
savings pairwise reward masking infeasible `c` with `-Inf`. Attaches the aggregate money moment
`M_supplied = ∫ m dΛ` and, on the savings choice, `constrained`, the share whose saving is the
lowest grid node the constraint allows.
"""
function cia_household(p = cia_params)
    money  = GriddedContinuous(p.m_min, p.m_max, p.N_m; spacing = :log)
    layout = GriddedLayout(:wealth => money, :income => Discrete(p.y_grid))
    g      = collect(Float64, axisvalues(money))

    shock   = MarkovStage(layout; axis = :income, transition_matrix = p.P_y')
    receipt = IncomeStage(layout)            # (1+r)·m + w·y  — money is the asset
    # Clower constraint: consumption cannot exceed the real money carried in. The
    # pairwise reward is the consumption-savings payoff expanded so the mask can
    # read the cash on hand `before` and the income just received.
    choose = ContinuousArgmaxStage(layout; axis = :wealth,
        reward = (; before, after, income, env) -> begin
            c = before - after
            c > 0 || return typemin(Float64)
            c > carried_in(before, income, env) / env.P ? -Inf : u_crra(c, Val(p.σ))
        end)
    # Constrained: the grid node below the chosen saving would spend more than the money carried in.
    choose = with_moments(choose;
        constrained = at_start((; wealth, income, cell, env) -> begin
            j = searchsortedfirst(g, cell.destinations - 1e-12) - 1
            j == 0 || wealth - g[j] > carried_in(wealth, income, env) / env.P ? 1.0 : 0.0
        end))
    savings = choose ∘ TimeDiscountingStage(layout; β = p.β)

    hh = shock ∘ receipt ∘ savings
    return moments_at_end(hh;
        M_supplied = :wealth)
end

"The money carried into the period, recovered from cash on hand `(1+r)·m + w·y` after receipt."
carried_in(cash, income, env) = (cash - env.w * income) / (1 + env.r)


# Env (plain function, no AbstractBlock) #
#----------------------------------------#

"""
Env for the partial-equilibrium CIA experiment: fixed real return `r`, wage
`w`, and price level `P`. No market clears — one inner solve at this env
delivers the stationary money distribution.
"""
cia_env(p = cia_params) = (; r = p.r, w = p.w, P = p.P)
