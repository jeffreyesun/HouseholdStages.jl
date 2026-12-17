###########################################################
# Occupational choice under collateral — Buera–Shin (2013) #
###########################################################

# Each period an agent with wealth `a` and entrepreneurial ability `z` chooses an
# occupation. A WORKER earns the wage `w`. An ENTREPRENEUR rents capital `k ≤ λ·a`
# at user cost `r+δ`, hires labour `l` at `w`, and keeps the profit of the
# span-of-control technology `z·(k^α l^{1−α})^{1−ν}`. Labour is chosen freely and
# capital is rented within the period, so the profit has a closed form:
#
#     π(a, z) = πₗ(k, z) − (r+δ)·k,   k = min(λ·a, kᵘ(z)),
#
# with `πₗ(k, z)` the profit net of the optimal wage bill and `kᵘ(z)` the
# unconstrained scale. Both occupations save out of cash-on-hand `(1+r)a + income`.
# A poor agent cannot post the collateral that would make entrepreneurship pay, so
# the wealth needed to enter falls with ability, and able-but-poor agents enter
# only after saving up. This file builds the stationary block; a transition after
# a reform is the caller's.
#
# The household block, in time order:
#
#     Income ∘ Savings ∘ AbilityShock ∘ OccChoice
#   = WealthChangeStage(:wealth) ∘ ConsumptionSavingsStage(:wealth)
#       ∘ MarkovStage(:z) ∘ ArgmaxStage(:occupation)
#
# `Income`       — `WealthChangeStage`: `a ↦ (1+r)a + w` for a worker, `(1+r)a + π(a, z)`
#                  for an entrepreneur, the closure reading the `:occupation` axis.
# `Savings`      — `ConsumptionSavingsStage`: next wealth `a'` out of cash-on-hand, CRRA.
# `AbilityShock` — `MarkovStage` on `:z`: with probability `ψ` ability is kept, otherwise
#                  redrawn from the discretised Pareto distribution.
# `OccChoice`    — `ArgmaxStage` on the two-level `:occupation` axis: knowing next period's
#                  `(a', z')`, pick the occupation with the higher value. The reward is zero
#                  and independent of the incoming occupation, so the choice is made afresh
#                  every period.
#
# Placing the choice last makes the start of the chain the production point: `V` at the
# start is the value of `(a, z, occupation)` with this period's occupation already chosen,
# and the stationary `Λ` at the end is the joint distribution at production. Prices `w` and
# `r` are fixed (partial equilibrium); the transition after a financial reform is the
# caller's.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct BueraShinParams
    α     :: Float64 = 0.33                  # capital share inside the span-of-control technology
    ν     :: Float64 = 0.21                  # span of control: entrepreneur's share of output
    δ     :: Float64 = 0.06                  # depreciation
    r     :: Float64 = 0.03                  # interest rate (fixed)
    w     :: Float64 = 1.00                  # wage (fixed)
    λ     :: Float64 = 1.5                   # collateral multiple: k ≤ λ·a
    β     :: Float64 = 0.904                 # discount factor
    σ     :: Float64 = 1.5                   # CRRA curvature
    ψ     :: Float64 = 0.894                 # probability of keeping ability
    η     :: Float64 = 4.15                  # Pareto tail of ability
    z_cdf :: Vector{Float64} = [0.0, 0.40, 0.60, 0.75, 0.85, 0.92, 0.96, 0.98, 0.99, 1.0]   # ability bins (cdf edges)
    N_a   :: Int     = 300
    a_min :: Float64 = 0.001                 # wealth floor (positive, so every entrepreneur rents some capital)
    a_max :: Float64 = 1000.0
end

Base.Broadcast.broadcastable(p::BueraShinParams) = Ref(p)

const buera_shin_params = BueraShinParams()


# Ability process #
#-----------------#

"Pareto(η) ability discretised at each cdf bin's midpoint quantile; returns `(z_grid, probabilities)`."
function pareto_ability(p::BueraShinParams)
    lo, hi = p.z_cdf[1:end-1], p.z_cdf[2:end]
    z_grid = (1 .- (lo .+ hi) ./ 2) .^ (-1 / p.η)
    return (z_grid, hi .- lo)
end

"Keep ability with probability `ψ`, else redraw from `probs`: row-stochastic `P[z, z']`."
reset_transition(probs, ψ) = ψ .* [i == j for i in eachindex(probs), j in eachindex(probs)] .+ (1 - ψ) .* probs'


# Static entrepreneur problem (closed form) #
#-------------------------------------------#

"Labour and capital exponents `(a_l, a_k)` of `z·k^{a_k}·l^{a_l}`."
exponents(env) = ((1 - env.α) * (1 - env.ν), env.α * (1 - env.ν))

"Profit net of the optimal wage bill at capital `k`: `πₗ(k, z) = (1−a_l)(a_l/w)^{a_l/(1−a_l)}(z k^{a_k})^{1/(1−a_l)}`."
function profit_after_labour(k, z, env)
    a_l, a_k = exponents(env)
    return (1 - a_l) * (a_l / env.w)^(a_l / (1 - a_l)) * (z * k^a_k)^(1 / (1 - a_l))
end

"Unconstrained capital `kᵘ(z)` solving `∂πₗ/∂k = r + δ`."
function k_unconstrained(z, env)
    a_l, a_k = exponents(env)
    e = a_k / (1 - a_l)
    A = profit_after_labour(1.0, z, env)
    return (A * e / (env.r + env.δ))^(1 / (1 - e))
end

"Capital operated under the collateral constraint, `k = min(λa, kᵘ(z))`."
k_operated(a, z, env) = min(env.λ * a, k_unconstrained(z, env))

"Entrepreneurial profit `π(a, z) = πₗ(k, z) − (r+δ)k` at the collateral-feasible `k`."
function entrepreneur_profit(a, z, env)
    k = k_operated(a, z, env)
    return profit_after_labour(k, z, env) - (env.r + env.δ) * k
end

"Marginal product of capital net of the optimal labour choice, `∂πₗ/∂k` at the operated `k`."
function mpk(a, z, env)
    a_l, a_k = exponents(env)
    k = k_operated(a, z, env)
    return a_k / (1 - a_l) * profit_after_labour(k, z, env) / k
end

"Period income by occupation (1 worker, 2 entrepreneur)."
occupation_income(a, z, occupation, env) = occupation > 1.5 ? entrepreneur_profit(a, z, env) : env.w


# Household chain assembly #
#--------------------------#

"The `(wealth, z, occupation)` layout and the ability transition matrix."
function buera_shin_layout(p = buera_shin_params)
    z_grid, probs = pareto_ability(p)
    layout = GriddedLayout(
        :wealth     => GriddedContinuous(p.a_min, p.a_max, p.N_a; spacing = :log),
        :z          => Discrete(z_grid),
        :occupation => Discrete([1.0, 2.0]),
    )
    return (layout, reset_transition(probs, p.ψ))
end

"""
Build the Buera–Shin household block
`WealthChangeStage ∘ ConsumptionSavingsStage ∘ MarkovStage(:z) ∘ ArgmaxStage(:occupation)`.
Moments read at the production point: mean wealth, the entrepreneur share, capital
operated, the share of entrepreneurs at the collateral limit, and mean log-MPK, each summed
over entrepreneurs only; and the mass at the top wealth node.
"""
function buera_shin_household(p = buera_shin_params)
    layout, P_z = buera_shin_layout(p)

    income  = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, z, occupation, env) ->
            (1 + env.r) * wealth + occupation_income(wealth, z, occupation, env))
    savings = ConsumptionSavingsStage(layout;
        β       = p.β,
        utility = (; c) -> u_crra(c, Val(p.σ)),
        axis    = :wealth)
    ability = MarkovStage(layout; axis = :z, transition_matrix = P_z')
    choice  = ArgmaxStage(layout; axis = :occupation, reward = zeros(2, 2))

    entre(occupation) = occupation > 1.5 ? 1.0 : 0.0
    a_top = last(axis_grid(layout, :wealth))
    return moments_at_end(income ∘ savings ∘ ability ∘ choice;
        mean_a        = :wealth,
        entre_share   = (; occupation) -> entre(occupation),
        mean_k        = (; wealth, z, occupation, env) -> entre(occupation) * k_operated(wealth, z, env),
        constrained   = (; wealth, z, occupation, env) ->
            entre(occupation) * (env.λ * wealth < k_unconstrained(z, env)),
        log_mpk       = (; wealth, z, occupation, env) -> entre(occupation) * log(mpk(wealth, z, env)),
        top_mass      = (; wealth) -> wealth == a_top ? 1.0 : 0.0)
end

"Prices, technology and the collateral multiple read by the closures."
buera_shin_env(p = buera_shin_params; λ = p.λ) = (; r = p.r, w = p.w, δ = p.δ, α = p.α, ν = p.ν, λ)
