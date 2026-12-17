######################################################################
# Constantinides and Duffie (1996) — the household's trading problem #
######################################################################

# A continuum of infinitely lived households with CRRA utility (risk aversion α, discount factor
# β = e^{−ρ}) trade a stock and a one-period riskless bond. Household i's labor income is
#
#     I_it = δ_it·C_t − D_t,        δ_it = exp(Σ_{s≤t} (η_is·y_s − y_s²/2)),   η_is iid N(0, 1),
#
# with C_t aggregate consumption and D_t the stock's dividend. The household's share δ_it takes a
# permanent shock each period, whose cross-sectional variance y² moves with the aggregate state. The
# paper builds y from the prices,
#
#     y_{t+1}² = 2/(α(α+1)) · (log M_{t+1} − log β + α·log(C_{t+1}/C_t)),
#
# M the stochastic discount factor that prices the assets, which makes no trade an equilibrium:
# each household keeps its one share, holds no bonds and consumes δ_it·C_t.
#
# The block is that household's problem at the given prices. Holding one share hedges the −D_t in
# income exactly, so in holdings net of that share, x = n − 1 shares (n the shares held) and b bonds,
# the budget is
#
#     C_it + x_t·P_t + b_t·B_t = δ_it·C_t + x_{t−1}·(P_t + D_t) + b_{t−1},
#
# income δ_it·C_t with a unit-root shock and nothing else. The problem is homogeneous of degree one
# in (δ_it·C_t, net wealth), so dividing by permanent income δ_it·C_t,
#
#     v(m) = max_{a ≥ 0, θ}  u(m − a) + β·E[(gψ)^{1−α} · v(m')],
#     m'   = 1 + (R_f + θ·(R_s − R_f))·a / (gψ),
#
# with m cash on hand, a net saving, θ its stock share, g the aggregate growth factor and
# ψ = exp(η·y − y²/2) the household's own. The no-trade point is m = 1, a = 0.
#
# Aggregate states are iid (boom, recession), so the period's prices are the same in every state and
# the household's state is m alone. With ψ unbounded below, a household that borrowed could be left
# owing more than any future income, so a ≥ 0, the grid's lower edge, is the model's natural
# borrowing limit. η is drawn on a Gauss–Hermite rule.
#
# Each period, in time order:
#
#   savings      — `ConsumptionSavingsStage` on `:wealth`: consume, carry a ≥ 0 forward.
#   share        — `ArgmaxStage` growing `:θ` from one level to the share grid.
#   draw         — `MarkovStage` growing `:s` to the joint (aggregate state, η) nodes.
#   reweight     — `PointwiseScaleStage`: V by (gψ)^{1−α}, Λ untouched, the CRRA normalisation.
#   returns      — `WealthChangeStage`: a ↦ 1 + R_p·a/(gψ).
#   forget_share — `ForgetfulSumStage` on `:θ`.
#   forget_draw  — `ForgetfulSumStage` on `:s`.

using HouseholdStages
using LinearAlgebra


# Parameters #
#------------#

# Annual, chosen for illustration. The prices are the inputs, as in the paper's construction; y in
# each state is backed out of them.
@kwdef struct ConstantinidesDuffieParams
    α      :: Float64 = 4.0                      # relative risk aversion
    β      :: Float64 = 0.90                     # e^{−ρ}
    π      :: Vector{Float64} = [0.5, 0.5]       # iid (boom, recession)
    g      :: Vector{Float64} = [1.04, 1.00]     # aggregate consumption growth
    R_f    :: Float64 = 1.02                     # riskless gross return
    R_s    :: Vector{Float64} = [1.20, 0.90]     # stock gross return
    n_η    :: Int     = 9                        # Gauss–Hermite nodes on η
    N_low  :: Int     = 41                       # cash-on-hand nodes on [0, 1] …
    N_high :: Int     = 210                      # … and above 1, up to m_max
    m_max  :: Float64 = 12.0
    θ_min  :: Float64 = -1.0
    θ_max  :: Float64 = 3.0
    N_θ    :: Int     = 41                       # stock-share grid on [θ_min, θ_max]
end

Base.Broadcast.broadcastable(p::ConstantinidesDuffieParams) = Ref(p)

const constantinides_duffie_params = ConstantinidesDuffieParams()


# Prices and the income dispersion they imply #
#---------------------------------------------#

"The discount factor `M` by aggregate state, pinned by the bond and the stock in two states: `E[M] = 1/R_f`, `E[M·R_s] = 1`."
sdf(p = constantinides_duffie_params) = [p.π'; (p.π .* p.R_s)'] \ [1 / p.R_f, 1.0]

"""
The paper's y² by aggregate state, `2/(α(α+1))·(log M − log β + α·log g)`. A negative one is an
error: there `M` falls below the representative agent's kernel `β·g^{−α}`, which no trade rules out.
"""
function income_variance(p = constantinides_duffie_params)
    y² = 2 / (p.α * (p.α + 1)) .* (log.(sdf(p)) .- log(p.β) .+ p.α .* log.(p.g))
    all(>=(0), y²) || error("Constantinides–Duffie: the prices imply y² = $y²; no trade needs M ≥ β·g^{−α} in every state.")
    return y²
end

"Gauss–Hermite nodes and weights for a standard normal, by the Golub–Welsch eigenproblem."
function gauss_hermite(n)
    F = eigen(SymTridiagonal(zeros(n), sqrt.(1.0:n-1)))
    return F.values, F.vectors[1, :] .^ 2
end

"""
The joint draw's nodes, aggregate state `k` by η node: the state, the weight `π_k·w_η`, and the
growth `g_k·ψ` of permanent income, `ψ = exp(η·y_k − y_k²/2)`.
"""
function draw_nodes(p = constantinides_duffie_params)
    η, w = gauss_hermite(p.n_η)
    y    = sqrt.(income_variance(p))
    K    = length(p.π)
    ψ    = exp.(η .* y' .- (y .^ 2)' ./ 2)
    return (; state  = vec(ones(Int, p.n_η) .* (1:K)'),
              weight = vec(w .* p.π'),
              growth = vec(ψ .* p.g'))
end


# Household chain assembly #
#--------------------------#

"""
The cash-on-hand grid, log-spaced on `[0, 1]` and again above 1: dense near a = 0, where saving is
chosen, and near m = 1, the no-trade point, which is a node.
"""
function cash_grid(p = constantinides_duffie_params)
    return vcat(log_nodes(0.0, 1.0, p.N_low), log_nodes(1.0, p.m_max, p.N_high + 1)[2:end])
end

"`n` points on `[lo, hi]`, spaced evenly in `log(1 + x − lo)` so they crowd toward `lo`."
log_nodes(lo, hi, n) = lo - 1 .+ exp.(range(0.0, log(hi - lo + 1); length = n))

"The layout with the share grid and the draw's nodes at full size; the chain's other layouts resize them to one level."
function cd_full_layout(p = constantinides_duffie_params)
    return GriddedLayout(
        :wealth => GriddedContinuous(cash_grid(p)),
        :θ      => Discrete(collect(range(p.θ_min, p.θ_max; length = p.N_θ))),
        :s      => Discrete(collect(1:p.n_η * length(p.π))))
end

"""
Build the Constantinides–Duffie block `savings ∘ share ∘ draw ∘ reweight ∘ returns ∘ forget_share ∘
forget_draw` over normalised cash on hand. Savings carries mass, consumption and mean cash on hand
by `:wealth`.
"""
function constantinides_duffie_household(p = constantinides_duffie_params)
    full    = cd_full_layout(p)
    chosen  = resize_axis(full, :s, 1)
    shocked = resize_axis(full, :θ, 1)
    layout  = resize_axis(chosen, :θ, 1)
    (; weight) = draw_nodes(p)

    savings = with_moments(ConsumptionSavingsStage(layout; β = p.β, utility = CRRA(p.α));
        mass        = at_start(1.0;           by = (:wealth,)),
        consumption = at_start(consumption(); by = (:wealth,)),
        mean_m      = at_start(:wealth))    # cash on hand, before consuming
    share = ArgmaxStage(layout, chosen; axis = :θ, reward = zeros(p.N_θ, 1))
    draw  = MarkovStage(chosen, full; axis = :s, transition_matrix = reshape(weight, :, 1))
    α = p.α
    reweight = PointwiseScaleStage(full; backward = (; s, env) -> env.growth[s]^(1 - α), forward = 1.0)
    returns  = WealthChangeStage(full;
        wealth_post = (; wealth, θ, s, env) ->
            1 + (env.R_f + θ * (env.R_s[env.state[s]] - env.R_f)) * wealth / env.growth[s])
    forget_share = ForgetfulSumStage(full; axis = :θ)
    forget_draw  = ForgetfulSumStage(shocked; axis = :s)

    return savings ∘ share ∘ draw ∘ reweight ∘ returns ∘ forget_share ∘ forget_draw
end


# Env #
#-----#

"The prices the household takes as given, and the draw's state and growth `gψ` by node."
function constantinides_duffie_env(p = constantinides_duffie_params)
    (; state, growth) = draw_nodes(p)
    return (; p.R_f, p.R_s, state, growth)
end
