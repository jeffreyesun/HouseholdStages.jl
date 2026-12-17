##################################################################
# Bachmann–Caballero–Engel (2013) — lumpy and maintenance investment #
##################################################################

# A firm with profit z·k^α adjusts its capital in lumps under a fixed cost ξ
# drawn each period from a uniform distribution. Beside the lumpy choice it
# undertakes maintenance investment that needs no fixed cost: every period it
# replaces a share χ of depreciation, so a firm that does not adjust lets its
# capital decay only at (1−χ)·δ. One period is
#
#     Shock ∘ CostDraw ∘ Profit ∘ Depreciate ∘ Invest ∘ Discount
#
# Shock      — `MarkovStage` on `:z` (Rouwenhorst AR(1) in logs).
# CostDraw   — `MarkovStage` on `:xi`, the iid fixed cost on a uniform grid.
# Profit     — `UtilityStage`, z·k^α less the maintenance investment χ·δ·k.
# Depreciate — `WealthChangeStage` on `:k`, k ↦ (1 − (1−χ)δ)·k, the decay
#              maintenance does not replace; the geometric grid puts this
#              decay on a node both at the default χ and at χ = 0.
# Invest     — `ArgmaxStage` on `:k`, reward on (before, after, xi): keeping the
#              stock is free; adjusting pays for the investment and the fixed
#              cost ξ.
# Discount   — `TimeDiscountingStage`, β.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct BCEParams
    α     :: Float64 = 0.5               # curvature of profit
    δ     :: Float64 = 0.10
    χ     :: Float64 = 1 - (1 - sqrt(1 - δ)) / δ   # share of depreciation replaced by maintenance (0.487)
    β     :: Float64 = 0.95
    ξ_max :: Float64 = 0.6               # fixed cost ~ U[0, ξ_max]
    N_ξ   :: Int     = 5
    ρ_z   :: Float64 = 0.85
    σ_z   :: Float64 = 0.20
    N_z   :: Int     = 7
    N_k   :: Int     = 255
    k_min :: Float64 = 0.25
end

Base.Broadcast.broadcastable(p::BCEParams) = Ref(p)

const bce_params = BCEParams()


# Grids and rewards #
#-------------------#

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

"The share of capital that decays in a period without lumpy investment."
decay(p=bce_params) = (1 - p.χ) * p.δ

"""
Geometric capital grid, four nodes per period's full depreciation `δ`. It does not depend on `χ`: at
the default `χ` the decay `(1−χ)·δ` is exactly two nodes, and without maintenance it is four.
"""
k_grid(p=bce_params) = p.k_min .* (1 - p.δ) .^ (-(0:p.N_k-1) ./ 4)

"The fixed-cost grid: midpoints of `N_ξ` equal bins of `[0, ξ_max]`."
ξ_grid(p=bce_params) = p.ξ_max .* ((1:p.N_ξ) .- 0.5) ./ p.N_ξ

"Reward of moving capital from `kd` to `k′` at fixed cost `ξ`: keeping is free."
capital_reward(kd, k′, ξ) = k′ == kd ? 0.0 : -(k′ - kd) - ξ


# Firm block #
#------------#

"""
The Bachmann–Caballero–Engel firm block `Shock ∘ CostDraw ∘ Profit ∘ Depreciate ∘ Invest ∘ Discount`
on `(k, z, xi)`, with maintenance investment attached to the profit, and adjusters, lumpy investment,
mass by (k, z) and the log target of adjusters by z attached to the investment choice.
"""
function bce_firm(p=bce_params)
    log_z, P_z = rouwenhorst(p.ρ_z, p.σ_z, p.N_z)
    grid = k_grid(p)
    layout = GriddedLayout(
        :k  => GriddedContinuous(grid),
        :z  => Discrete(exp.(log_z)),
        :xi => Discrete(ξ_grid(p)),
    )
    adjusts(cell) = cell.destinations != cell.k ? 1.0 : 0.0
    maintenance(k) = p.χ * p.δ * k

    shock      = MarkovStage(layout; axis = :z, transition_matrix = P_z')
    cost_draw  = MarkovStage(layout; axis = :xi, transition_matrix = fill(1 / p.N_ξ, p.N_ξ, p.N_ξ))
    earn       = with_moments(UtilityStage(layout; utility = (; k, z) -> z * k^p.α - maintenance(k));
                              maintenance = at_start((; k) -> maintenance(k)))
    depreciate = WealthChangeStage(layout; axis = :k, wealth_post = (; k) -> (1 - decay(p)) * k)
    invest     = with_moments(ArgmaxStage(layout; axis = :k, reward = (; before, after, xi) -> capital_reward(before, after, xi));
                              adjusters   = at_start((; cell) -> adjusts(cell); by = (:k, :z)),
                              firms       = at_start(1.0; by = (:k, :z)),
                              lumpy       = at_start((; k, cell) -> grid[cell.destinations] - k),
                              log_target  = at_start((; cell) -> adjusts(cell) * log(grid[cell.destinations]); by = :z),
                              adjusters_z = at_start((; cell) -> adjusts(cell); by = :z))
    discount   = TimeDiscountingStage(layout; β = p.β)

    return moments_at_end(shock ∘ cost_draw ∘ earn ∘ depreciate ∘ invest ∘ discount; mean_k = :k)
end
