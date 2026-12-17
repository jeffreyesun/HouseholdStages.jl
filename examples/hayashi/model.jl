##########################################################
# Tobin's q with constant returns — Hayashi (1982)       #
##########################################################

# A firm with constant returns earns operating profit `π·k`, buys or sells capital at the price
# `p_k`, and pays an installation cost `(φ/2)·i²/k` symmetric in gross investment
# `i = k' − (1−δ)k`. Profit and installation cost are both homogeneous of degree one in `(k, i)`,
# so the value is linear in capital, `V(k) = q·k`, and marginal q equals average q.
#
#     profit ∘ invest
#   = UtilityStage(π·k) ∘ (ArgmaxStage(:k) ∘ TimeDiscountingStage)
#
# With constant returns every firm invests at one rate `i/k = x` and grows at `g = x − δ`, so a
# stationary cross-section exists only at `g = 0`. The profit rate `π` is set at the value that
# makes `x = δ` the optimum (`hayashi_profit_rate`); every firm then holds its capital, and any
# distribution of `k` is stationary.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct HayashiParams
    p_k   :: Float64 = 1.0      # purchase (and resale) price of capital
    φ     :: Float64 = 2.0      # installation cost (φ/2)·i²/k
    δ     :: Float64 = 0.10     # depreciation
    r     :: Float64 = 0.05     # discount rate, β = 1/(1+r)
    N_k   :: Int     = 80       # capital grid points
    k_min :: Float64 = 1.0
    k_max :: Float64 = 10.0
end

Base.Broadcast.broadcastable(p::HayashiParams) = Ref(p)

const hayashi_params = HayashiParams()

discount_factor(p::HayashiParams) = 1 / (1 + p.r)

"Tobin's q at the investment rate `x`: the FOC `p_k + φ·x` (ex-dividend value of installed capital)."
tobin_q(p::HayashiParams, x) = p.p_k + p.φ * x

"""
The profit rate `π` at which `i/k = δ` is optimal: with `q = tobin_q(p, δ)` the ex-dividend value,
`q = β·(π − p_k·δ − (φ/2)·δ² + q)`.
"""
function hayashi_profit_rate(p::HayashiParams)
    β, q = discount_factor(p), tobin_q(p, p.δ)
    return q * (1 - β) / β + p.p_k * p.δ + p.φ / 2 * p.δ^2
end

"Purchase plus installation cost of moving from `k` to `k′`."
function investment_cost(p::HayashiParams, k, k′)
    i = k′ - (1 - p.δ) * k
    return p.p_k * i + p.φ / 2 * i^2 / k
end


# Firm block #
#------------#

"""
Build the Hayashi firm block `UtilityStage(π·k) ∘ (ArgmaxStage(:k) ∘ TimeDiscountingStage)`, with
`mean_k` and `mean_profit` moments attached.
"""
function hayashi_firm(p = hayashi_params)
    π_k    = hayashi_profit_rate(p)
    layout = GriddedLayout(:k => GriddedContinuous(p.k_min, p.k_max, p.N_k))

    profit = UtilityStage(layout; utility = (; k) -> π_k * k)
    invest = ArgmaxStage(layout; axis = :k,
                         reward = (; before, after) -> -investment_cost(p, before, after)) ∘
             TimeDiscountingStage(layout; β = discount_factor(p))

    return moments_at_end(profit ∘ invest;
        mean_k      = :k,
        mean_profit = (; k) -> π_k * k)
end

"Exogenous env: partial equilibrium, prices live in the parameters."
hayashi_env(p = hayashi_params) = (; r = p.r)
