##################################################################
# Cooper–Haltiwanger (2006) — convex, fixed and irreversibility   #
##################################################################

# A plant with profit z·k^θ chooses next year's capital each year against
# three adjustment frictions at once: a convex cost γ/2·(i/k)²·k, two fixed
# costs paid whenever it invests or disinvests — F·k of capital and the share
# 1−λ of the year's profit — and a resale price p_s < 1 on capital sold. All three are rewards of one
# `ArgmaxStage` on the capital pair; inaction — keeping the depreciated stock —
# is the one free move. One year is
#
#     Shock ∘ Profit ∘ Depreciate ∘ Invest ∘ Discount
#
# Shock      — `MarkovStage` on `:z` (Rouwenhorst AR(1) in logs).
# Profit     — `UtilityStage`, z·k^θ.
# Depreciate — `WealthChangeStage` on `:k`, k ↦ (1−δ)·k. The capital grid is
#              geometric with two steps per year's depreciation, so the stock
#              lands exactly on a node.
# Invest     — `ArgmaxStage` on `:k`, reward on (before, after, z): the price of
#              the investment i = k′ − (1−δ)k (p_s if sold), the convex cost,
#              and the fixed costs F·k + (1−λ)·z·k^θ unless k′ is the
#              depreciated stock.
# Discount   — `TimeDiscountingStage`, β.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct CHParams
    θ     :: Float64 = 0.592              # curvature of profit
    δ     :: Float64 = 0.069
    β     :: Float64 = 0.95
    γ     :: Float64 = 0.049              # convex adjustment cost
    F     :: Float64 = 0.039              # fixed cost per unit of capital
    λ     :: Float64 = 0.796              # share of the year's profit kept when adjusting
    p_s   :: Float64 = 0.975              # resale price of capital
    ρ_z   :: Float64 = 0.885
    σ_z   :: Float64 = 0.30
    N_z   :: Int     = 7
    N_k   :: Int     = 200
    k_min :: Float64 = 1.0
end

Base.Broadcast.broadcastable(p::CHParams) = Ref(p)

const ch_params = CHParams()


# Grids and the adjustment cost #
#-------------------------------#

"""
Rouwenhorst discretization of `x' = ρ x + σ ε` into `n` states; returns `(grid, P)` with `P`
row-stochastic.
"""
function rouwenhorst(ρ::Real, σ::Real, n::Integer)
    p = (1 + ρ) / 2
    P = [p (1 - p); (1 - p) p]
    for m in 3:n
        Pprev = P
        P = zeros(m, m)
        P[1:m-1, 1:m-1] .+= p .* Pprev
        P[1:m-1, 2:m]   .+= (1 - p) .* Pprev
        P[2:m, 1:m-1]   .+= (1 - p) .* Pprev
        P[2:m, 2:m]     .+= p .* Pprev
        P[2:m-1, :]     ./= 2
    end
    ψ = σ * sqrt((n - 1) / (1 - ρ^2))
    return (collect(range(-ψ, ψ; length = n)), P)
end

"Geometric capital grid, two nodes per year's depreciation."
k_grid(p=ch_params) = p.k_min .* (1 - p.δ) .^ (-(0:p.N_k-1) ./ 2)

"Profit z·k^θ."
profit(z, k, p=ch_params) = z * k^p.θ

"""
Reward of moving from the depreciated stock `kd` to `k′` at productivity `z`: the price of the
investment, `p_s` on capital sold, the convex cost on the investment rate, and the fixed costs
`F·k + (1−λ)·z·k^θ` unless `k′ = kd`.
"""
function investment_reward(kd, k′, z, p=ch_params)
    k = kd / (1 - p.δ)
    i = k′ - kd
    k′ == kd && return 0.0
    return -(i > 0 ? i : p.p_s * i) - p.γ / 2 * (i / k)^2 * k - p.F * k - (1 - p.λ) * profit(z, k, p)
end

"Investment rate i/k of a plant at depreciated stock `kd` moving to `k′`."
investment_rate(kd, k′, p=ch_params) = (k′ - kd) / (kd / (1 - p.δ))


# Firm block #
#------------#

"""
The Cooper–Haltiwanger firm block `Shock ∘ Profit ∘ Depreciate ∘ Invest ∘ Discount` on `(k, z)`, with
the moments of the investment-rate distribution attached to the investment choice.
"""
function ch_firm(p=ch_params)
    log_z, P_z = rouwenhorst(p.ρ_z, p.σ_z, p.N_z)
    grid = k_grid(p)
    layout = GriddedLayout(
        :k => GriddedContinuous(grid),
        :z => Discrete(exp.(log_z)),
    )
    rate(k, cell) = investment_rate(k, grid[cell.destinations], p)

    shock      = MarkovStage(layout; axis = :z, transition_matrix = P_z')
    earn       = UtilityStage(layout; utility = (; k, z) -> profit(z, k, p))
    depreciate = WealthChangeStage(layout; axis = :k, wealth_post = (; k) -> (1 - p.δ) * k)
    invest     = with_moments(ArgmaxStage(layout; axis = :k, reward = (; before, after, z) -> investment_reward(before, after, z, p));
                              mean_rate = at_start((; k, cell) -> rate(k, cell)),
                              inaction  = at_start((; k, cell) -> abs(rate(k, cell)) < 0.01 ? 1.0 : 0.0),
                              spike     = at_start((; k, cell) -> rate(k, cell) > 0.2 ? 1.0 : 0.0),
                              negative  = at_start((; k, cell) -> rate(k, cell) < -0.01 ? 1.0 : 0.0))
    discount   = TimeDiscountingStage(layout; β = p.β)

    return moments_at_end(shock ∘ earn ∘ depreciate ∘ invest ∘ discount; mean_k = :k)
end
