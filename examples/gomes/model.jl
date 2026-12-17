#####################################################
# Costly external finance and investment — Gomes 2001 #
#####################################################

# A firm with capital `k` and idiosyncratic profitability `z` chooses next capital `k'`,
# paying a convex adjustment cost. Investment is financed first from operating profit;
# when the payout to shareholders
#
#     d = z·k^α − i − (φ/2)·i²/k,    i = k' − (1−δ)·k,
#
# would be negative, the firm raises the shortfall as new equity at a cost
# `λ₀ + λ₁·(−d)`. The shareholder's flow is `d − 𝟙{d<0}·(λ₀ + λ₁·(−d))`: kinked at `d = 0`,
# so firms short of cash bunch at zero payout and their investment moves with cash flow.
#
#     Invest ∘ Shock
#   = (ArgmaxStage(:k) ∘ TimeDiscountingStage) ∘ MarkovStage(:z)
#
# `Invest` — `ArgmaxStage` on `:k`: the reward reads the move (`before = k`, `after = k'`)
#            and the profitability axis `z`, and carries the whole kinked shareholder flow;
#            the continuation is discounted by `β = 1/(1+r)`.
# `Shock`  — `MarkovStage` on `:z`: profitability moves to next period's level.
#
# The block opens on the firm's state with `z` known, so its start value is the
# cum-dividend firm value `V(k, z)`. Prices are exogenous (partial equilibrium).

using HouseholdStages


# Parameters #
#------------#

@kwdef struct GomesParams
    α     :: Float64 = 0.60                 # curvature of operating profit z·k^α
    δ     :: Float64 = 0.15                 # depreciation
    φ     :: Float64 = 0.10                 # convex adjustment cost (φ/2)·i²/k
    λ₀    :: Float64 = 0.05                 # fixed cost of an equity issue
    λ₁    :: Float64 = 0.10                 # proportional cost per unit raised
    r     :: Float64 = 0.04                 # discount rate, β = 1/(1+r)
    ρ_z   :: Float64 = 0.80                 # persistence of log profitability
    σ_z   :: Float64 = 0.25                 # innovation std of log profitability
    N_z   :: Int     = 7
    N_k   :: Int     = 120                  # capital grid points, log-spaced
    k_min :: Float64 = 1.0
    k_max :: Float64 = 300.0
end

Base.Broadcast.broadcastable(p::GomesParams) = Ref(p)

const gomes_params = GomesParams()


# Profitability process #
#-----------------------#

"Rouwenhorst discretization of `x' = ρx + σε` into `n` states: `(grid, P)`, `P` row-stochastic."
function rouwenhorst(ρ::Real, σ::Real, n::Integer)
    p = (1 + ρ) / 2
    P = [p (1 - p); (1 - p) p]
    for m in 3:n
        Q = zeros(m, m)
        Q[1:m-1, 1:m-1] .+= p .* P
        Q[1:m-1, 2:m]   .+= (1 - p) .* P
        Q[2:m, 1:m-1]   .+= (1 - p) .* P
        Q[2:m, 2:m]     .+= p .* P
        Q[2:m-1, :]     ./= 2
        P = Q
    end
    ψ = σ * sqrt((n - 1) / (1 - ρ^2))
    return (collect(range(-ψ, ψ; length = n)), P)
end

capital_grid(p::GomesParams) = exp.(range(log(p.k_min), log(p.k_max); length = p.N_k))


# Payout and the shareholder's flow #
#-----------------------------------#

"Gross investment `k' − (1−δ)k`."
investment(p::GomesParams, k, k′) = k′ - (1 - p.δ) * k

"Payout before financing costs: operating profit less investment and its adjustment cost."
function payout(p::GomesParams, k, k′, z)
    i = investment(p, k, k′)
    return z * k^p.α - i - p.φ / 2 * i^2 / k
end

"Flow to shareholders: the payout, less the cost of issuing equity when it is negative."
issuance_cost(p::GomesParams, d) = d < 0 ? p.λ₀ + p.λ₁ * (-d) : 0.0
shareholder_flow(p::GomesParams, d) = d - issuance_cost(p, d)


# Firm block #
#------------#

"""
The Gomes firm block `(ArgmaxStage(:k) ∘ TimeDiscountingStage) ∘ MarkovStage(:z)` on `(k, z)`.
The investment argmax reports the chosen `k'` and its retained continuation as the `k_next` and
`continuation` policies and the issuing, kink and i/k statistics as moments; the block reports
`mean_k` and `mean_z`. The investment reward reads `before = k`, `after = k'` and `z`, and carries
the kinked shareholder flow.
"""
function gomes_firm(p = gomes_params)
    log_z, P_z = rouwenhorst(p.ρ_z, p.σ_z, p.N_z)
    grid        = capital_grid(p)

    layout = GriddedLayout(
        :k => Discrete(grid),
        :z => Discrete(exp.(log_z)),
    )

    invest = ArgmaxStage(layout; axis = :k,
        reward = (; before, after, z) -> shareholder_flow(p, payout(p, before, after, z))) ∘
        TimeDiscountingStage(layout; β = 1 / (1 + p.r))
    invest = with_moments(invest;
        k_next       = policy((; k_next) -> k_next),
        continuation = policy((; cell) -> cell.V_end),
        issue_mass   = at_start((; k, z, cell) ->
            payout(p, k, grid[cell.destinations], z) < 0.0 ? 1.0 : 0.0),
        kink_mass    = at_start((; k, z, cell) ->
            (k′ = grid[cell.destinations];
             payout(p, k, k′, z) >= 0.0 && cell.destinations < p.N_k &&
                 payout(p, k, grid[cell.destinations + 1], z) < 0.0 ? 1.0 : 0.0)),
        mean_ik      = at_start((; k, z, cell) ->
            investment(p, k, grid[cell.destinations]) / k),
        ik_by_z      = at_start((; k, z, cell) ->
            investment(p, k, grid[cell.destinations]) / k; by = :z),
        z_mass       = at_start(1.0; by = :z))
    shock = MarkovStage(layout; axis = :z, transition_matrix = P_z')

    return moments_at_end(invest ∘ shock; mean_k = :k, mean_z = :z,
        edge_mass = (; k) -> k == first(grid) || k == last(grid) ? 1.0 : 0.0)
end

"Exogenous env: the discount rate only."
gomes_env(p = gomes_params) = (; r = p.r)
