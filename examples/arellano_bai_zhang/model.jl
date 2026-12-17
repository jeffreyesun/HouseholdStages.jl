##################################################################
# Arellano, Bai and Zhang (2012) — firm investment on priced debt #
##################################################################

# An owner-managed firm with productivity `z`, capital `k` and one-period bonds `a` (`a < 0` is
# debt). Each period in good standing it chooses to repay or default. Default discharges the debt,
# the lenders seize the capital (the firm restarts at the smallest capital level), and the firm is
# excluded from credit until it is readmitted with probability `ψ`. The
# firm then chooses next capital `k'` and next bonds `a'`; lenders price the debt by its default
# risk and by what they recover from the pledged capital,
#
#     q(a', k', z) = (1/(1+rf)) · E[ (1 − D) + D · min(1, ρ_rec·(1−δ)k' / (−a')) | z ],
#
# so the budget is `c = x − k' − q(a', k', z)·a'`. The schedule `q` is the caller's fixed point,
# solved in `steady_state.jl`. Time order, `∘` running the left stage first:
#
#   Shock ∘ Default ∘ SeizeCapital ∘ Discharge ∘ Receipt ∘ Invest ∘ PayCapital ∘ Borrow ∘ Readmit
#
# Status levels: 1 good standing, 2 excluded, 3 defaulted this period.

using HouseholdStages
using LinearAlgebra: dot


# Parameters #
#------------#

@kwdef struct ABZParams
    β      :: Float64 = 0.85                # owner's discount factor (β(1+rf) < 1: a borrowing motive)
    σ      :: Float64 = 2.0                 # CRRA of the owner's payout
    rf     :: Float64 = 0.04                # lenders' risk-free rate
    α      :: Float64 = 0.30                # curvature of production z·k^α
    δ      :: Float64 = 0.10                # depreciation
    ρ_rec  :: Float64 = 0.50                # share of depreciated capital lenders recover on default
    ψ      :: Float64 = 0.50                # readmission probability

    ρ_z :: Float64 = 0.80                   # productivity AR(1) persistence (logs)
    σ_z :: Float64 = 0.30                   # productivity unconditional std (logs)
    N_z :: Int     = 5

    N_k   :: Int     = 7
    k_min :: Float64 = 0.5
    k_max :: Float64 = 4.5

    N_a   :: Int     = 90
    a_min :: Float64 = -5.0                 # the wealth axis holds cash on hand and next bonds
    a_max :: Float64 = 8.0
end

Base.Broadcast.broadcastable(p::ABZParams) = Ref(p)

const abz_params = ABZParams()


# Productivity process #
#----------------------#

"Rouwenhorst `(z_grid, P)` for a log-AR(1) on `N` states, levels normalised to a stationary mean of 1; `P[from, to]`."
function rouwenhorst(N::Int, ρ::Real, σ::Real)
    p = (1 + ρ) / 2
    Θ = [p (1 - p); (1 - p) p]
    for n in 3:N
        Z = zeros(n - 1)
        Θ = p * [Θ Z; Z' 0] + (1 - p) * [Z Θ; 0 Z'] + (1 - p) * [Z' 0; Θ Z] + p * [0 Z'; Z Θ]
        Θ[2:end-1, :] ./= 2
    end
    z = exp.(collect(range(-σ * sqrt(N - 1), σ * sqrt(N - 1); length = N)))
    π = stationary_distribution(Θ)
    return z ./ dot(π, z), Θ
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


# Grids and plain-data helpers #
#------------------------------#

"The wealth grid, dense over debt, with `0` on it; returns `(grid, index of 0)`."
function wealth_grid(p::ABZParams)
    n_neg = round(Int, 0.7 * p.N_a)
    neg   = collect(range(p.a_min, 0.0; length = n_neg))
    pos   = collect(range(0.0, p.a_max; length = p.N_a - n_neg + 1))[2:end]
    return vcat(neg, pos), n_neg
end

capital_grid(p::ABZParams) = collect(range(p.k_min, p.k_max; length = p.N_k))

"Capital seizure `K[to, from]` on the `:k` axis: a firm that has just defaulted drops to the smallest capital."
seize_matrix(status, N_k) = status == 3 ? [to == 1 ? 1.0 : 0.0 for to in 1:N_k, from in 1:N_k] :
                                          [to == from ? 1.0 : 0.0 for to in 1:N_k, from in 1:N_k]

"The payout reward `M[a', x]` for one `(k', z, status)` stratum: `c = x − q(a',k',z)·a'`; an excluded firm holds `a' = 0`."
function borrow_reward(g, qcol, σ, rf, excluded::Bool, idx0::Int)
    M = fill(-Inf, length(g), length(g))
    for (after, a_next) in enumerate(g), (before, x) in enumerate(g)
        excluded && after != idx0 && continue
        q = a_next ≥ 0 ? 1 / (1 + rf) : qcol[after]
        c = x - q * a_next
        c > 0 && (M[after, before] = u_crra(c, Val(σ)))
    end
    return M
end


# Household block #
#-----------------#

"""
The ABZ firm block: productivity shock, default with capital seizure, receipt, the capital choice,
its payment, the priced bond choice, readmission. The price schedule `q[a', k', z]` arrives in
`env.q`. Moments: mean capital, mean debt, and, on the default stage, the mass that defaults and the
good-standing mass entering it, whose ratio is the default rate; the default stage also tabulates
the `default_choice` policy, the status each cell chooses.
"""
function abz_firm(p = abz_params)
    z_grid, P_z = rouwenhorst(p.N_z, p.ρ_z, p.σ_z)
    g, idx0     = wealth_grid(p)
    kgrid       = capital_grid(p)

    layout = GriddedLayout(:wealth => GriddedContinuous(g), :k => Discrete(kgrid),
                           :z => Discrete(z_grid), :status => Discrete([1, 2, 3]))

    shock   = MarkovStage(layout; axis = :z, transition_matrix = P_z')
    default = DefaultStage(layout; default_index = 3,
        avail = (; before, after) -> before == 1 ? after != 2 : after == before)
    default = with_moments(default;
        default_choice = policy((; status_next) -> status_next),
        default_mass   = at_end((; status) -> status == 3 ? 1.0 : 0.0),
        good_mass      = at_start((; status) -> status == 1 ? 1.0 : 0.0))
    seize   = MarkovStage(layout; axis = :k,
        transition_matrix = (; status) -> seize_matrix(status, p.N_k))
    discharge = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; status, wealth) -> status == 3 ? 0.0 : wealth)
    receipt = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, k, z) -> z * k^p.α + (1 - p.δ) * k + wealth)
    invest  = ArgmaxStage(layout; axis = :k,
        reward = (; wealth) -> [wealth - kn < g[1] ? -Inf : 0.0 for kn in kgrid, _ in kgrid])
    pay     = WealthChangeStage(layout; axis = :wealth,
        wealth_post = (; wealth, k) -> wealth - k)
    borrow  = ArgmaxStage(layout; axis = :wealth,
        reward = (; k, z, status, env) -> borrow_reward(g,
            view(env.q, :, findfirst(==(k), kgrid), findfirst(==(z), z_grid)),
            p.σ, p.rf, status != 1, idx0)) ∘ TimeDiscountingStage(layout; β = p.β)
    readmit = MarkovStage(layout; axis = :status,
        transition_matrix = [1.0 0.0 0.0; p.ψ (1 - p.ψ) 0.0; 0.0 1.0 0.0]')

    hh = shock ∘ default ∘ seize ∘ discharge ∘ receipt ∘ invest ∘ pay ∘ borrow ∘ readmit
    hh = moments_at_end(hh;
        mean_k    = :k,
        mean_debt = (; wealth) -> max(-wealth, 0.0),
        excluded  = (; status) -> status == 2 ? 1.0 : 0.0)
    return (; hh, grid = g, idx0, kgrid, z_grid, P_z)
end

"The environment at a price schedule `q[a', k', z]`."
abz_env(q::AbstractArray, p = abz_params) = (; p.rf, q)
