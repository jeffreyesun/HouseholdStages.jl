#################################################################
# Midrigan and Xu (2014) — entry into a modern sector under a   #
# collateral constraint                                         #
#################################################################

# A producer with net worth `a` and productivity `z` works in one of two sectors.
# In the TRADITIONAL sector it earns a capital-free income `w`. In the MODERN sector
# it rents capital up to a collateral limit `k ≤ λ·a` and earns the static profit
#
#     π(a, z) = z·k^α − (r+δ)·k,   k = min(k*, λ·a),   k* = (α z / (r+δ))^{1/(1−α)},
#
# exactly the `collateral_investment` producer. After producing, a traditional producer
# may ENTER the modern sector, paying a fixed cost `F` out of cash-on-hand; a modern
# producer may leave for free. The new sector takes effect next period. Net worth
# accumulates by saving, so the poor-but-productive are kept out twice: they cannot
# pay `F`, and once in they would run a capital stock capped by `λ·a`.
#
# Block (time order), library stages only:
#
#   Produce ∘ Choose ∘ PayEntry ∘ SetSector ∘ Forget ∘ Savings ∘ ProductivityShock
#
# `Produce`   — `WealthChangeStage(:wealth)`: cash-on-hand `(1+r)·a + income(a, z, sector)`.
# `Choose`    — `ArgmaxStage(:switch)` grows the choice axis 1→2 ({stay, switch}); reward 0,
#               except that entry is unavailable (−Inf) when cash-on-hand cannot cover `F`.
# `PayEntry`  — `WealthChangeStage(:wealth)`: a traditional producer that switches pays `F`.
# `SetSector` — `WealthChangeStage(:sector)`: a switcher flips sector.
# `Forget`    — `ForgetfulSumStage(:switch)`: collapses the choice axis 2→1.
# `Savings`   — `ConsumptionSavingsStage(:wealth)`: next net worth `a'`, CRRA over `c`.
# `ProductivityShock` — `MarkovStage(:z)`: AR(1)-in-logs productivity, drawn for next period.
#
# With the shock last, the stationary end-of-chain distribution is the joint of
# (net worth, productivity, sector) at the production point, so the production moments
# read directly off it. Prices `r, w` are exogenous (partial equilibrium).

using HouseholdStages
using LinearAlgebra: dot


# Parameters #
#------------#

@kwdef struct MidriganXuParams
    α     :: Float64 = 0.33       # capital curvature of modern technology z·k^α
    δ     :: Float64 = 0.06       # depreciation
    r     :: Float64 = 0.04       # exogenous interest rate (PE); user cost r+δ
    w     :: Float64 = 0.8        # traditional-sector income (capital-free)
    λ     :: Float64 = 1.5        # collateral multiple: k ≤ λ·a
    F     :: Float64 = 2.0        # fixed cost of entering the modern sector
    β     :: Float64 = 0.93       # discount factor, β(1+r) < 1
    σ     :: Float64 = 1.5        # CRRA curvature
    ρ_z   :: Float64 = 0.90       # persistence of log productivity
    σ_z   :: Float64 = 0.30       # innovation std of log productivity
    N_z   :: Int     = 7          # productivity states
    N_a   :: Int     = 300        # net-worth grid points
    a_min :: Float64 = 0.05       # net-worth floor
    a_max :: Float64 = 200.0      # net-worth ceiling
end

Base.Broadcast.broadcastable(p::MidriganXuParams) = Ref(p)

const midrigan_xu_params = MidriganXuParams()

const TRADITIONAL = 1.0
const MODERN      = 2.0


# Productivity process #
#----------------------#

"Rouwenhorst discretization of `x' = ρx + σε` into `n` states: `(grid, P)`, `P` row-stochastic."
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

"Stationary distribution of a row-stochastic `P` by power iteration."
function stationary_distribution(P::AbstractMatrix; tol = 1e-14, max_iter = 100_000)
    π = fill(1 / size(P, 1), size(P, 1))
    for _ in 1:max_iter
        πn = P' * π
        maximum(abs, πn .- π) < tol && return πn ./ sum(πn)
        π = πn
    end
    return π ./ sum(π)
end


# Technology (closed forms) #
#---------------------------#

"Unconstrained capital `k* = (αz/(r+δ))^{1/(1−α)}`."
k_unconstrained(z, env) = (env.α * z / (env.r + env.δ))^(1 / (1 - env.α))

"Capital a modern producer runs under the collateral limit, `min(k*, λa)`."
k_operated(a, z, env) = min(k_unconstrained(z, env), env.λ * a)

"Modern-sector profit `z·k^α − (r+δ)·k` at the collateral-feasible capital."
function modern_profit(a, z, env)
    k = k_operated(a, z, env)
    return z * k^env.α - (env.r + env.δ) * k
end

"Period income by sector: `w` in the traditional sector, the constrained profit in the modern one."
sector_income(a, z, sector, env) = sector == MODERN ? modern_profit(a, z, env) : env.w

"Marginal product of capital `αz·k^{α−1}` of a modern producer."
mpk(a, z, env) = env.α * z * k_operated(a, z, env)^(env.α - 1)


# Block #
#-------#

"""
The `(net worth, productivity, sector)` layouts and the productivity transition: `layout` carries
the `:switch` choice axis as a singleton, `full` carries it at {1 = stay, 2 = switch}.
"""
function midrigan_xu_layouts(p = midrigan_xu_params)
    log_z, P_z = rouwenhorst(p.ρ_z, p.σ_z, p.N_z)
    z_raw  = exp.(log_z)
    z_grid = z_raw ./ dot(stationary_distribution(P_z), z_raw)
    base = (:wealth => GriddedContinuous(p.a_min, p.a_max, p.N_a; spacing = :log),
            :z      => Discrete(z_grid),
            :sector => GriddedContinuous([TRADITIONAL, MODERN]))
    layout = GriddedLayout(base..., :switch => Discrete([1]))
    full   = GriddedLayout(base..., :switch => Discrete([1, 2]))
    return (; layout, full, P_z)
end

"""
The Midrigan–Xu producer block
`Produce ∘ Choose ∘ PayEntry ∘ SetSector ∘ Forget ∘ Savings ∘ ProductivityShock`, with moments
on the production-point distribution: the modern share, and among modern producers their capital,
the share constrained by collateral, and the first two moments of log MPK. On the distribution
entering `PayEntry`, over (cash-on-hand, z, sector): the mass that switches and the total mass.
"""
function midrigan_xu_household(p = midrigan_xu_params)
    (; layout, full, P_z) = midrigan_xu_layouts(p)

    produce = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, z, sector, env) -> (1 + env.r) * wealth + sector_income(wealth, z, sector, env))
    choose = ArgmaxStage(layout, full; axis = :switch,
        reward = (; before, after, wealth, sector, env) ->
            after == 2 && sector == TRADITIONAL && wealth - env.F < p.a_min ? -Inf : 0.0)
    payentry = with_moments(WealthChangeStage(full; axis = :wealth,
            wealth_post = (; wealth, sector, switch, env) ->
                switch == 2 && sector == TRADITIONAL ? wealth - env.F : wealth);
        switch_mass = at_start((; switch) -> switch == 2 ? 1.0 : 0.0; by = (:wealth, :z, :sector)),
        cell_mass   = at_start(1.0; by = (:wealth, :z, :sector)))
    setsector = WealthChangeStage(full; axis = :sector,
        wealth_post = (; sector, switch) -> switch == 2 ? TRADITIONAL + MODERN - sector : sector)
    forget  = ForgetfulSumStage(full; axis = :switch)
    savings = ConsumptionSavingsStage(layout; β = p.β, utility = (; c) -> u_crra(c, Val(p.σ)), axis = :wealth)
    shock   = MarkovStage(layout; axis = :z, transition_matrix = P_z')

    modern(sector) = sector == MODERN ? 1.0 : 0.0
    hh = produce ∘ choose ∘ payentry ∘ setsector ∘ forget ∘ savings ∘ shock
    return moments_at_end(hh;
        mean_a            = :wealth,
        modern_share      = (; sector) -> modern(sector),
        modern_k          = (; wealth, z, sector, env) -> modern(sector) * k_operated(wealth, z, env),
        modern_output     = (; wealth, z, sector, env) -> modern(sector) * z * k_operated(wealth, z, env)^env.α,
        modern_constrained = (; wealth, z, sector, env) -> modern(sector) * (env.λ * wealth < k_unconstrained(z, env)),
        modern_log_mpk    = (; wealth, z, sector, env) -> modern(sector) * log(mpk(wealth, z, env)),
        modern_log_mpk_sq = (; wealth, z, sector, env) -> modern(sector) * log(mpk(wealth, z, env))^2)
end

"Exogenous env: interest rate, traditional income, collateral multiple, technology and entry cost."
midrigan_xu_env(p = midrigan_xu_params) = (; r = p.r, w = p.w, λ = p.λ, α = p.α, δ = p.δ, F = p.F)
