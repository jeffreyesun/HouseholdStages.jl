##################################################################
# Caballero–Engel (1999) — generalized (S,s) adjustment hazard    #
##################################################################

# A firm with profit z·k^α lets its capital depreciate and adjusts it in lumps.
# Each period it draws a random fixed cost of adjusting; whether it adjusts is
# a logit in the value of adjusting less the mean cost F against the value of
# keeping its stock, so the probability of adjusting — the adjustment hazard —
# rises smoothly with the gap between its capital and its target instead of
# jumping at an (S,s) band. One period is
#
#     Shock ∘ Profit ∘ Depreciate ∘ Reset ∘ Decide ∘ Invest ∘ Discount
#
# Shock      — `MarkovStage` on `:z` (Rouwenhorst AR(1) in logs).
# Profit     — `UtilityStage`, z·k^α.
# Depreciate — `WealthChangeStage` on `:k`, k ↦ (1−δ)·k, on a geometric grid
#              with two nodes per period's depreciation.
# Reset      — `MarkovStage` on `:adjust`, every firm back to `:keep`.
# Decide     — `LogitChoiceStage` on `:adjust`: keep, or adjust at cost F; the
#              logit scale ε is the dispersion of the random fixed cost.
# Invest     — `ArgmaxStage` on `:k`, reward on (before, after, adjust): a keeper
#              stays where it is; an adjuster buys or sells capital at price 1.
# Discount   — `TimeDiscountingStage`, β.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct CEParams
    α     :: Float64 = 0.5               # curvature of profit
    δ     :: Float64 = 0.10
    β     :: Float64 = 0.95
    F     :: Float64 = 0.20              # mean fixed cost of adjusting
    ε     :: Float64 = 0.10              # dispersion of the fixed cost (logit scale)
    ρ_z   :: Float64 = 0.85
    σ_z   :: Float64 = 0.20
    N_z   :: Int     = 7
    N_k   :: Int     = 80
    k_min :: Float64 = 1.0
end

Base.Broadcast.broadcastable(p::CEParams) = Ref(p)

const ce_params = CEParams()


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

"Geometric capital grid, two nodes per period's depreciation."
k_grid(p=ce_params) = p.k_min .* (1 - p.δ) .^ (-(0:p.N_k-1) ./ 2)

"Column-stochastic `[after, before]` on `[:keep, :adjust]`: every firm back to `:keep`."
reset_kernel() = [1.0 1.0;
                  0.0 0.0]

"Cost `C[after, before]` of the adjustment decision: adjusting costs F on average."
decision_cost(p=ce_params) = [0.0 0.0;
                              p.F p.F]

"Reward of moving capital from `kd` to `k′`: a keeper may not move; an adjuster pays for its investment."
capital_reward(kd, k′, adjust) = adjust == :keep ? (k′ == kd ? 0.0 : -Inf) : -(k′ - kd)


# Firm block #
#------------#

"""
The Caballero–Engel firm block `Shock ∘ Profit ∘ Depreciate ∘ Reset ∘ Decide ∘ Invest ∘ Discount` on
`(k, z, adjust)`, with adjusters and mass by (k, z) attached to the decision, and the log target of
adjusters by z attached to the investment.
"""
function ce_firm(p=ce_params)
    log_z, P_z = rouwenhorst(p.ρ_z, p.σ_z, p.N_z)
    grid = k_grid(p)
    layout = GriddedLayout(
        :k      => GriddedContinuous(grid),
        :z      => Discrete(exp.(log_z)),
        :adjust => Discrete([:keep, :adjust]),
    )
    adjusting(adjust) = adjust == :adjust ? 1.0 : 0.0

    shock      = MarkovStage(layout; axis = :z, transition_matrix = P_z')
    earn       = UtilityStage(layout; utility = (; k, z) -> z * k^p.α)
    depreciate = WealthChangeStage(layout; axis = :k, wealth_post = (; k) -> (1 - p.δ) * k)
    reset      = MarkovStage(layout; axis = :adjust, transition_matrix = reset_kernel())
    decide     = with_moments(LogitChoiceStage(layout; axis = :adjust, cost_matrix = decision_cost(p), ε = p.ε);
                              adjusters = at_end((; adjust) -> adjusting(adjust); by = (:k, :z)),
                              firms     = at_end(1.0; by = (:k, :z)))
    invest     = with_moments(ArgmaxStage(layout; axis = :k, reward = (; before, after, adjust) -> capital_reward(before, after, adjust));
                              log_target = at_start((; adjust, cell) -> adjusting(adjust) * log(grid[cell.destinations]); by = :z),
                              adjusters_z = at_start((; adjust) -> adjusting(adjust); by = :z))
    discount   = TimeDiscountingStage(layout; β = p.β)

    return moments_at_end(shock ∘ earn ∘ depreciate ∘ reset ∘ decide ∘ invest ∘ discount; mean_k = :k)
end
