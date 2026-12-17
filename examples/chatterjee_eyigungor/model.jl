###########################################################
# Chatterjee and Eyigungor (2012) — long-term sovereign debt #
###########################################################

# A sovereign with a stochastic endowment `y` owes a stock of long-term bonds `b ≥ 0`. Each period
# a share `λ` of the stock matures and the rest pays a coupon `κ`, so a sovereign in good standing
# pays `(λ + (1−λ)κ)·b` and issues `b' − (1−λ)b` new bonds at the price `q(b', y)`:
#
#     c = y − (λ + (1−λ)κ)·b + q(b', y)·(b' − (1−λ)b).
#
# The payoff depends on the debt both before and after the choice, so the issuance step is a
# `LogitChoiceStage` on the `:debt` axis whose cost `C[b', b] = −u(c)` is built from the price
# schedule in `env.q`; the default choice is a `LogitChoiceStage` on `:status`. Their small
# extreme-value taste shocks (scales `ε_b`, `ε_D`) smooth both policies, which the bond-price fixed
# point needs to converge. Default discharges the debt and excludes the sovereign, who loses output
# `max(0, d0·y + d1·y²)`, until readmission with probability `ψ`. Risk-neutral lenders price the
# bond at
#
#     q(b', y) = E[ (1 − D(b', y')) · (λ + (1−λ)(κ + q(b'', y'))) | y ] / (1 + rf),
#
# with `b''` next period's issuance policy; that fixed point is the caller's, in `steady_state.jl`.
# Time order, `∘` running the left stage first:
#
#   Shock ∘ Default ∘ Discharge ∘ Issue ∘ Readmit
#
# Status levels: 1 good standing, 2 excluded, 3 defaulted this period.

using HouseholdStages
using LinearAlgebra: dot


# Parameters #
#------------#

@kwdef struct CEParams
    β   :: Float64 = 0.954                 # quarterly discount factor
    σ   :: Float64 = 2.0                   # CRRA
    rf  :: Float64 = 0.01                  # lenders' quarterly risk-free rate
    λ   :: Float64 = 0.05                  # share of the stock maturing each quarter (5-year maturity)
    κ   :: Float64 = 0.03                  # coupon on the non-maturing stock
    ψ   :: Float64 = 0.0385                # readmission probability (mean exclusion 6.5 years)
    d0  :: Float64 = -0.18819              # output loss in default: max(0, d0·y + d1·y²)
    d1  :: Float64 = 0.24558
    ε_D :: Float64 = 0.01                  # scale of the taste shock on the default choice
    ε_b :: Float64 = 0.01                  # scale of the taste shock on the issuance choice

    ρ_y :: Float64 = 0.948                 # endowment AR(1) persistence (logs)
    σ_y :: Float64 = 0.086                 # endowment unconditional std (logs): 0.027 / √(1 − ρ²)
    N_y :: Int     = 9

    N_b   :: Int     = 80
    b_max :: Float64 = 1.6                 # debt stock in units of quarterly mean output
end

Base.Broadcast.broadcastable(p::CEParams) = Ref(p)

const ce_params = CEParams()


# Endowment process #
#-------------------#

"Rouwenhorst `(y_grid, P)` for a log-AR(1) on `N` states, levels normalised to a stationary mean of 1; `P[from, to]`."
function rouwenhorst(N::Int, ρ::Real, σ::Real)
    p = (1 + ρ) / 2
    Θ = [p (1 - p); (1 - p) p]
    for n in 3:N
        Z = zeros(n - 1)
        Θ = p * [Θ Z; Z' 0] + (1 - p) * [Z Θ; 0 Z'] + (1 - p) * [Z' 0; Θ Z] + p * [0 Z'; Z Θ]
        Θ[2:end-1, :] ./= 2
    end
    y = exp.(collect(range(-σ * sqrt(N - 1), σ * sqrt(N - 1); length = N)))
    π = stationary_distribution(Θ)
    return y ./ dot(π, y), Θ
end

"The stationary distribution of a row-stochastic `P`, by power iteration."
function stationary_distribution(P::AbstractMatrix; tol = 1e-12, maxiter = 10_000)
    π = fill(1 / size(P, 1), size(P, 1))
    for _ in 1:maxiter
        π_new = P' * π
        maximum(abs.(π_new .- π)) < tol && return π_new
        π = π_new
    end
    return π
end


# Rewards as plain data #
#-----------------------#

"The default cost `C[to, from]` on `:status`: good standing may repay or default; the other levels stay put."
default_cost() = [from == 1 ? (to == 2 ? Inf : 0.0) : (to == from ? 0.0 : Inf) for to in 1:3, from in 1:3]

"Output while excluded, `y − max(0, d0·y + d1·y²)`."
excluded_output(y, p) = y - max(0.0, p.d0 * y + p.d1 * y^2)

"""
The issuance payoff `M[b', b]` for one `(y, status)` stratum: `u(c)` at
`c = y − (λ + (1−λ)κ)·b + q(b', y)·(b' − (1−λ)b)`; an excluded sovereign holds `b' = 0` and
consumes its excluded output.
"""
function issue_reward(bgrid, qcol, y, excluded::Bool, p)
    M = fill(-Inf, length(bgrid), length(bgrid))
    if excluded
        M[1, :] .= u_crra(excluded_output(y, p), Val(p.σ))
        return M
    end
    service = p.λ + (1 - p.λ) * p.κ
    for (after, bn) in enumerate(bgrid), (before, b) in enumerate(bgrid)
        c = y - service * b + qcol[after] * (bn - (1 - p.λ) * b)
        c > 0 && (M[after, before] = u_crra(c, Val(p.σ)))
    end
    return M
end


# Household block #
#-----------------#

"""
The Chatterjee–Eyigungor sovereign block: endowment shock, default, discharge, priced issuance of
long-term debt, readmission. The schedule `q[b', y]` arrives in `env.q`. Moments: mean debt, the
mass defaulting each period as a share of all sovereigns (excluded ones included), the excluded
share, the defaulting and good-standing mass by `(debt, endowment)` at the default choice, and the
spread-weighted and good-standing mass leaving the issuance choice, and the mass at the debt cap. Returns the built `issue`
chain beside the block, for the price fixed point's one-period pushes.
"""
function ce_household(p = ce_params)
    y_grid, P_y = rouwenhorst(p.N_y, p.ρ_y, p.σ_y)
    bgrid       = collect(range(0.0, p.b_max; length = p.N_b))

    layout = GriddedLayout(:debt => GriddedContinuous(bgrid), :y => Discrete(y_grid),
                           :status => Discrete([1, 2, 3]))

    shock     = MarkovStage(layout; axis = :y, transition_matrix = P_y')
    default   = LogitChoiceStage(layout; axis = :status, ε = p.ε_D, cost_matrix = default_cost())
    default   = with_moments(default;
        default_rate = at_end((; status) -> status == 3 ? 1.0 : 0.0),
        default_mass = at_end((; status) -> status == 3 ? 1.0 : 0.0; by = (:debt, :y)),
        good_mass    = at_start((; status) -> status == 1 ? 1.0 : 0.0; by = (:debt, :y)))
    discharge = WealthChangeStage(layout; axis = :debt,
        wealth_post = (; status, debt) -> status == 1 ? debt : 0.0)
    issue     = LogitChoiceStage(layout; axis = :debt, ε = p.ε_b,
        cost_matrix = (; y, status, env) -> .-issue_reward(bgrid,
            view(env.q, :, findfirst(==(y), y_grid)), y, status != 1, p)) ∘
                TimeDiscountingStage(layout; β = p.β)
    issue     = with_moments(issue;
        issue_spread = at_end((; debt, y, status, env) -> status == 1 ?
            min(spread_bps(env.q[argmin(abs.(bgrid .- debt)), findfirst(==(y), y_grid)], p), 1e5) : 0.0),
        issue_mass   = at_end((; status) -> status == 1 ? 1.0 : 0.0))
    readmit   = MarkovStage(layout; axis = :status,
        transition_matrix = [1.0 0.0 0.0; p.ψ (1 - p.ψ) 0.0; 0.0 1.0 0.0]')
    readmit   = with_moments(readmit;
        mean_debt = at_end(:debt),
        mean_y    = at_end(:y),
        excluded  = at_end((; status) -> status == 2 ? 1.0 : 0.0),
        debt_cap  = at_end((; debt) -> debt == last(bgrid) ? 1.0 : 0.0))

    hh = shock ∘ default ∘ discharge ∘ issue ∘ readmit
    return (; hh, bgrid, y_grid, P_y, issue)
end

"The environment at a price schedule `q[b', y]`."
ce_env(q::AbstractMatrix) = (; q)
