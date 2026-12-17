#############################################################################
# Krusell, Mukoyama and Şahin (2010) — precautionary saving with bargaining #
#############################################################################

# Workers are employed or unemployed and self-insure with one asset, the claim
# a = (1 + r − δ)(k + p·x) to capital and the firms' equity. An employed worker
# is paid w = ω(a), Nash-bargained every period with its firm; because a poor
# worker's outside option is worse, ω rises in a, and that slope is the paper's
# extra motive to save. An unemployed worker gets home production h. After the
# saving choice a job ends at rate σ and an unemployed worker finds one at
# λ_w = χ·θ^(1−η), θ the market tightness. The worker's problem is the block:
#
#     Receipt ∘ ConsumptionSavings ∘ Returns ∘ EmploymentTransition
#
#   Receipt              — `IncomeStage`: cash a + ω(a) employed, a + h unemployed,
#                          ω read from `env` as its values on a coarse grid of a.
#   ConsumptionSavings   — `ConsumptionSavingsStage`: save s ≥ 0, consume the rest.
#   Returns              — `WealthChangeStage`: next period's a = (1 + r − δ)·s.
#   EmploymentTransition — `MarkovStage` on `:employment`: separation σ, finding λ_w.
#
# The firm's value of a match, J(a) = y − ω(a) + (1 − σ)/(1 + r − δ)·J(ψ_e(a)),
# follows its worker's path, and is a second block of the same timing:
#
#     Profit ∘ Pay ∘ FollowWorker ∘ Returns ∘ Survive
#
# The wage function, tightness and the interest rate are the equilibrium, and the
# caller's: `steady_state.jl` bargains ω node by node, backs out the vacancy cost
# from free entry at the calibrated θ, and clears the asset market in r.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct KMSParams
    β     :: Float64 = 0.995     # discount factor; one period is six weeks
    ζ     :: Float64 = 1.0       # CRRA curvature; 1 is log
    δ     :: Float64 = 0.0125    # depreciation
    α     :: Float64 = 0.36      # capital share, zF(k) = z·k^α per job
    z     :: Float64 = 1.0       # aggregate productivity
    h     :: Float64 = 1.4       # home production of the unemployed
    σ     :: Float64 = 0.05      # separation rate
    χ     :: Float64 = 0.675     # matching efficiency, M(u, v) = χ·u^η·v^(1−η)
    η     :: Float64 = 0.72      # matching elasticity
    γ     :: Float64 = 0.72      # worker's bargaining power
    θ     :: Float64 = 1.0       # calibrated tightness; free entry backs out the vacancy cost
    N_a   :: Int     = 400       # wealth grid of the block
    N_ω   :: Int     = 50        # coarse grid the wage function is bargained on
    a_max :: Float64 = 500.0
    ω_max :: Float64 = 400.0     # last wage node; ω is flat past it, where it has converged
    # The bargain is unstable on a wealth grid too coarse to resolve the borrowing limit.
    KMSParams(fields...) = (p = new(fields...); @assert p.N_a >= 50; p)
end

Base.Broadcast.broadcastable(p::KMSParams) = Ref(p)

const kms_params = KMSParams()


# Prices and matching #
#---------------------#

"The worker's and the vacancy's matching probabilities at tightness `θ`."
matching_rates(θ, p = kms_params) = (λw = p.χ * θ^(1 - p.η), λf = p.χ * θ^(-p.η))

"The capital per job at which `r = zF′(k̃)`, the output net of rent per match, and the gross return on savings."
function kms_prices(r, p = kms_params)
    k̃ = (p.α * p.z / r)^(1 / (1 - p.α))
    return (; k̃, y = (1 - p.α) * p.z * k̃^p.α, R = 1 + r - p.δ)
end

"The employment kernel `K[to, from]` over (unemployed, employed): finding at `λ_w(θ)`, separation at σ."
function employment_kernel(θ, p = kms_params)
    (; λw) = matching_rates(θ, p)
    return [1 - λw  p.σ;
            λw      1 - p.σ]
end


# Interpolation #
#---------------#

"The piecewise-linear interpolant of `ys` on the ascending nodes `xs` at `x`, flat past either end."
function linear_interp(x, xs, ys)
    i = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
    t = clamp((x - xs[i]) / (xs[i+1] - xs[i]), 0, 1)
    return ys[i] + t * (ys[i+1] - ys[i])
end

"The bargained wage ω(a), interpolated from its values `env.ω` on the coarse nodes `env.ω_nodes`."
wage_at(a, env) = linear_interp(a, env.ω_nodes, env.ω)


# Grids #
#-------#

"The wealth axis, log-spaced so the region near the borrowing limit, where ω bends, is fine."
kms_wealth_axis(p = kms_params) = GriddedContinuous(0.0, p.a_max, p.N_a; spacing=:log, shift=10.0)

"The coarse nodes of a the wage function is bargained on; the last stays below `a_max` so cash on hand stays on the grid."
wage_nodes(p = kms_params) = axisvalues(GriddedContinuous(0.0, p.ω_max, p.N_ω; spacing=:log, shift=10.0))


# Worker block #
#--------------#

"""
The worker's block `Receipt ∘ ConsumptionSavings ∘ Returns ∘ EmploymentTransition` over
`(wealth, employment)`, employment 0 unemployed and 1 employed. Moments: the unemployment
rate and the wage bill at the start, mean wealth at the end.
"""
function kms_household(p = kms_params)
    layout = GriddedLayout(:wealth => kms_wealth_axis(p), :employment => Discrete([0.0, 1.0]))

    receipt = IncomeStage(layout; axis=:wealth,
        wealth_post=(; wealth, employment, env) -> wealth + employment * wage_at(wealth, env) + (1 - employment) * env.h)
    savings = ConsumptionSavingsStage(layout; β=p.β, utility=CRRA(p.ζ), axis=:wealth, method=:auto)
    returns = WealthChangeStage(layout; wealth_post=(; wealth, env) -> env.R * wealth, axis=:wealth)
    transition = MarkovStage(layout; axis=:employment, transition_matrix=(; env) -> employment_kernel(env.θ, p))

    return with_moments(receipt ∘ savings ∘ returns ∘ transition;
        unemployment=at_start((; employment) -> 1 - employment),
        wage_bill=at_start((; wealth, employment, env) -> employment * wage_at(wealth, env)),
        A=at_end(:wealth))
end

"The worker's env at interest rate `r` and wage values `ω` on the coarse nodes."
kms_env(r, ω, p = kms_params) = (; R = kms_prices(r, p).R, h = p.h, θ = p.θ, ω_nodes = wage_nodes(p), ω)


# Firm block #
#------------#

"""
The value of a filled job, `Profit ∘ Pay ∘ FollowWorker ∘ Returns ∘ Survive` over the
employed worker's wealth: the firm earns y − ω(a), its worker's wealth moves to cash on hand,
then along the employed saving policy read from `env`, then earns its return, and the match
survives at 1 − σ, discounted at 1 + r − δ, the equity's return.
"""
function kms_filled_job(p = kms_params)
    layout = GriddedLayout(:wealth => kms_wealth_axis(p))

    profit  = UtilityStage(layout; utility=(; wealth, env) -> env.y - wage_at(wealth, env))
    pay     = IncomeStage(layout; axis=:wealth, wealth_post=(; wealth, env) -> wealth + wage_at(wealth, env))
    follow  = DeterministicContinuousStage(layout; axis=:wealth,
        destination=(; wealth, env) -> linear_interp(wealth, env.cash, env.saving))
    returns = WealthChangeStage(layout; wealth_post=(; wealth, env) -> env.R * wealth, axis=:wealth)
    survive = TimeDiscountingStage(layout; β=FromEnv(:firm_discount))
    return profit ∘ pay ∘ follow ∘ returns ∘ survive
end

"The firm's env: the worker's prices and wages, and the employed saving policy `saving` on the cash grid `cash`."
kms_firm_env(r, ω, saving, p = kms_params) =
    (; kms_env(r, ω, p)..., y = kms_prices(r, p).y, cash = axisvalues(kms_wealth_axis(p)), saving,
       firm_discount = (1 - p.σ) / kms_prices(r, p).R)
