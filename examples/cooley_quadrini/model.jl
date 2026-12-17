#####################################################################
# Cooley–Quadrini (2001) — financial frictions and firm dynamics     #
#####################################################################

# A firm enters with little equity and a persistent productivity `z`. Each period it chooses
# next period's capital `k'` and debt `b'` together. Debt is riskless because it is capped by
# collateral, `(1+r)·b' ≤ θ·(1−δ)·k'`; equity is costly, because a negative payout is raised as
# new shares at a proportional cost `φ`. Shareholders discount at `β < 1/(1+r)`, so firms prefer
# debt and pay out what they cannot invest profitably; with debt riskless, firms borrow to the
# cap, so the debt half of the choice sits at a corner. A firm whose equity is small relative to
# its efficient scale retains everything and grows; a large one pays dividends. A fixed operating
# cost `c_f` makes continuing worthless for small, unproductive firms, which liquidate.
#
# The state is net worth `e` and productivity `z`. Capital and debt enter next period's state
# only through `e' = z'·k'^α + (1−δ)·k' − (1+r)·b'`, and nothing else about the past matters, so
# `(e, z)` is the whole state (the Cooley–Quadrini reduction). The choice of `(k', b')` moves
# both at once, as the illiquid choice does in `two_asset_hank`: it is routed onto an auxiliary
# `:plan` axis, each level one `(k', b')` pair, and summed away once `e'` is formed.
#
#     Entry ∘ ExogenousExit ∘ EndogenousExit ∘ Choose ∘ Discount ∘ Shock ∘ Produce ∘ Forget
#   = EntryStage ∘ ExogenousExit ∘ EndogenousExit ∘ ArgmaxStage(:plan) ∘ TimeDiscountingStage
#       ∘ MarkovStage(:z) ∘ WealthChangeStage(:e) ∘ ForgetfulSumStage(:plan)
#
# Backward this is
#
#     V(e,z) = s·max{ e , C(e,z) } + (1−s)·e,
#     C(e,z) = max_{(k',b')} [ flow(e − k' + b' − c_f) + β·E_{z'|z} V(z'k'^α + (1−δ)k' − (1+r)b', z') ],
#
# with `flow(d) = d` for `d ≥ 0` and `(1+φ)·d` for `d < 0`, and liquidation paying out `e`.
#
# Prices (`r`) and the entrant mass are exogenous: partial equilibrium.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct CooleyQuadriniParams
    α     :: Float64 = 0.50                 # curvature of output z·k^α (decreasing returns)
    δ     :: Float64 = 0.10                 # depreciation
    r     :: Float64 = 0.04                 # riskless rate on debt
    β     :: Float64 = 0.94                 # shareholders' discount factor, β(1+r) < 1
    θ     :: Float64 = 0.70                 # collateral: (1+r)·b' ≤ θ·(1−δ)·k'
    φ     :: Float64 = 1.00                 # proportional cost of issuing equity
    c_f   :: Float64 = 1.00                 # fixed operating cost, paid out of the payout
    ξ     :: Float64 = 0.02                 # exogenous exit rate
    M     :: Float64 = 1.0                  # entrant mass per period
    e_0   :: Float64 = 0.3                  # entrants' net worth
    ρ_z   :: Float64 = 0.95                 # persistence of log productivity
    σ_z   :: Float64 = 0.10                 # innovation std of log productivity
    N_z   :: Int     = 7
    N_e   :: Int     = 80                   # net-worth grid, log-spaced
    e_min :: Float64 = 0.05
    e_max :: Float64 = 100.0
    N_k   :: Int     = 60                   # capital levels a plan can pick, log-spaced
    k_min :: Float64 = 0.1
    k_max :: Float64 = 80.0
    leverage :: Vector{Float64} = [0.0, 0.25, 0.5, 0.75, 1.0]   # share of the collateral cap borrowed
end

Base.Broadcast.broadcastable(p::CooleyQuadriniParams) = Ref(p)

const cooley_quadrini_params = CooleyQuadriniParams()


# Productivity process #
#----------------------#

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

"Invariant distribution of a row-stochastic `P`, by power iteration."
function invariant_dist(P::AbstractMatrix; iters = 5000)
    π = fill(1 / size(P, 1), size(P, 1))
    for _ in 1:iters
        π = vec(π' * P)
    end
    return π ./ sum(π)
end

"Productivity grid `exp(log z)` and its transition matrix."
function productivity(p::CooleyQuadriniParams)
    log_z, P_z = rouwenhorst(p.ρ_z, p.σ_z, p.N_z)
    return (exp.(log_z), P_z)
end


# Plans, payout and next net worth #
#----------------------------------#

"Log-spaced net-worth grid."
net_worth_grid(p::CooleyQuadriniParams) = exp.(range(log(p.e_min), log(p.e_max); length = p.N_e))

"""
The plan menu as two plain vectors `(plan_k, plan_b)`: every capital level on a log grid paired
with every borrowing share of its collateral cap `θ(1−δ)k'/(1+r)`.
"""
function plans(p::CooleyQuadriniParams)
    k_levels = exp.(range(log(p.k_min), log(p.k_max); length = p.N_k))
    cap(k)   = p.θ * (1 - p.δ) * k / (1 + p.r)
    plan_k   = [k for ℓ in p.leverage for k in k_levels]
    plan_b   = [ℓ * cap(k) for ℓ in p.leverage for k in k_levels]
    return (plan_k, plan_b)
end

"Payout to shareholders: net worth less equity put into the plan, less the fixed operating cost."
payout(p::CooleyQuadriniParams, e, k′, b′) = e - k′ + b′ - p.c_f

"Shareholders' flow: the payout, grossed up by the issuance cost when it is negative."
shareholder_flow(p::CooleyQuadriniParams, d) = d < 0 ? (1 + p.φ) * d : d

"Next period's net worth after output and repayment."
next_net_worth(p::CooleyQuadriniParams, k′, b′, z′) = z′ * k′^p.α + (1 - p.δ) * k′ - (1 + p.r) * b′

"Entrants: mass `M` at the net-worth node nearest `e_0`, productivity drawn from the invariant distribution."
function entrant_distribution(p::CooleyQuadriniParams, e_grid, P_z)
    g = zeros(p.N_e, p.N_z, 1, 1)
    g[argmin(abs.(e_grid .- p.e_0)), :, 1, 1] .= p.M .* invariant_dist(P_z)
    return g
end


# Firm block #
#------------#

"""
The Cooley–Quadrini firm block on `(e, z)`, with the `(k', b')` choice routed through the
auxiliary `:plan` axis. Moments: the mass entering the period and the entrant-augmented
distribution over `(e, z)` at the entry stage; firm mass and mean net worth at the period
boundary; at the choice, the continuing mass, capital, debt, the mass issuing equity and the
mass borrowing at the collateral cap.
"""
function cooley_quadrini_firm(p = cooley_quadrini_params)
    z_grid, P_z    = productivity(p)
    plan_k, plan_b = plans(p)
    e_grid         = net_worth_grid(p)
    axes_base = (:e => GriddedContinuous(e_grid),
                 :z => Discrete(z_grid))
    layout = GriddedLayout(axes_base..., :plan => Discrete([1]), :exiting => Discrete([0]))
    full   = GriddedLayout(axes_base..., :plan => Discrete(collect(1:length(plan_k))), :exiting => Discrete([0]))

    entry   = EntryStage(layout; entry = entrant_distribution(p, e_grid, P_z))
    entry   = with_moments(entry;
        mass_in       = at_start(1.0),
        entering_mass = at_end(1.0; by = (:e, :z)))
    exog    = ExogenousExit(layout; survival = 1 - p.ξ, bequest = (; e) -> e)
    endog   = EndogenousExit(layout; bequest = (; e) -> e)        # liquidate when e beats continuing
    choose  = ArgmaxStage(layout, full; axis = :plan,
        reward = (; before, after, e) -> (j = Int(after);
                                  shareholder_flow(p, payout(p, e, plan_k[j], plan_b[j]))))
    choose  = with_moments(choose;
        continuing = at_end(1.0),
        mean_k     = at_end((; plan) -> plan_k[Int(plan)]),
        mean_b     = at_end((; plan) -> plan_b[Int(plan)]),
        issuing    = at_end((; plan, e) -> payout(p, e, plan_k[Int(plan)], plan_b[Int(plan)]) < 0 ? 1.0 : 0.0),
        at_cap     = at_end((; plan) -> Int(plan) > (length(p.leverage) - 1) * p.N_k ? 1.0 : 0.0))
    discount = TimeDiscountingStage(full; β = p.β)
    shock    = MarkovStage(full; axis = :z, transition_matrix = P_z')
    produce  = WealthChangeStage(full; axis = :e,                  # e ↦ z'k'^α + (1−δ)k' − (1+r)b'
        wealth_post = (; plan, z) -> next_net_worth(p, plan_k[Int(plan)], plan_b[Int(plan)], z))
    forget   = ForgetfulSumStage(full; axis = :plan)

    firm = entry ∘ exog ∘ endog ∘ choose ∘ discount ∘ shock ∘ produce ∘ forget
    return moments_at_end(firm; mass = 1.0, mean_e = :e)
end

"Exogenous env: the riskless rate (partial equilibrium)."
cooley_quadrini_env(p = cooley_quadrini_params) = (; r = p.r)
