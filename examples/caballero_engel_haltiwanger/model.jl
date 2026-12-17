##########################################################################
# Caballero, Engel and Haltiwanger (1997) — employment adjustment hazards #
##########################################################################
#
# A plant holds employment `n` and draws a productivity shock `z`. Each period it decides whether
# to adjust its workforce. The decision is a logit between KEEP and ADJUST: adjusting pays a fixed
# cost `F` and moves the plant to its best employment level; the logit noise (scale `ε`) is a random
# component of the adjustment cost. The probability of adjusting is therefore a smooth, increasing
# function of the value of closing the gap between actual and desired employment — the adjustment
# hazard of Caballero, Engel and Haltiwanger. It is `examples/lumpy_labor` with its keep-or-adjust
# argmax replaced by a `LogitChoiceStage` on an auxiliary `:act` axis:
#
#     Shock ∘ Profit ∘ Decide ∘ Move ∘ Forget ∘ Discount
#   = MarkovStage(:z) ∘ UtilityStage(z·n^θ − w·n) ∘ LogitChoiceStage(:act; keep 0, adjust F)
#     ∘ ArgmaxStage(:n; keep stays, adjust is free) ∘ ForgetfulSumStage(:act) ∘ TimeDiscountingStage(β)
#
# `Decide` grows the singleton `:act` axis to (keep, adjust): mass splits by the logit probability
# `P(adjust) = 1 / (1 + exp((V_keep − V_adjust + F)/ε))`. `Move` then lets the adjusting branch pick
# any employment level for free and pins the keeping branch where it is. `Forget` collapses `:act`.
#
# The backward sweep reproduces
#     V(n,z) = E_z'[ z'n^θ − w·n + ε·log( exp(βV(n,z')/ε) + exp((max_n' βV(n',z') − F)/ε) ) ].
#
# Partial equilibrium: the wage `w` and the discount rate are fixed; the aggregate employment
# response is the caller's.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct CEHParams
    θ     :: Float64 = 0.64                   # curvature of revenue z·n^θ
    w     :: Float64 = 0.50                   # wage
    F     :: Float64 = 0.20                   # mean fixed cost of adjusting employment
    ε     :: Float64 = 0.05                   # logit scale: dispersion of the random adjustment cost
    r     :: Float64 = 0.04                   # discount rate ⇒ β = 1/(1+r)
    ρ_z   :: Float64 = 0.90
    σ_z   :: Float64 = 0.10
    N_z   :: Int     = 7
    N_n   :: Int     = 60                     # log-spaced employment grid
    n_min :: Float64 = 0.15
    n_max :: Float64 = 13.0
end

Base.Broadcast.broadcastable(p::CEHParams) = Ref(p)

const ceh_params = CEHParams()


# Grids #
#-------#

"""
Rouwenhorst discretization of `x' = ρ x + σ ε` into `n` states; returns `(grid, P)`
with `P` row-stochastic.
"""
function rouwenhorst(ρ::Real, σ::Real, n::Integer)
    n == 1 && return ([0.0], reshape([1.0], 1, 1))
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
    ψ    = σ * sqrt((n - 1) / (1 - ρ^2))
    return (collect(range(-ψ, ψ; length = n)), P)
end

"Productivity levels and their row-stochastic transition matrix."
function productivity(p = ceh_params)
    log_z, P_z = rouwenhorst(p.ρ_z, p.σ_z, p.N_z)
    return (exp.(log_z), P_z)
end

"Log-spaced employment grid, so a gap in log employment is the same size everywhere."
employment_grid(p = ceh_params) = exp.(range(log(p.n_min), log(p.n_max); length = p.N_n))

"Desired (frictionless) employment `n*(z) = (θz/w)^{1/(1−θ)}`; the gap is `log n − log n*`."
n_star(z, p = ceh_params) = (p.θ * z / p.w)^(1 / (1 - p.θ))

"Flow profit, revenue `z·n^θ` net of the wage bill `w·n`."
ceh_profit(n, z, p = ceh_params) = z * n^p.θ - p.w * n


# Firm block #
#------------#

"""
Build the adjustment-hazard firm block
`MarkovStage(:z) ∘ UtilityStage ∘ LogitChoiceStage(:act) ∘ ArgmaxStage(:n) ∘ ForgetfulSumStage(:act) ∘ TimeDiscountingStage`.
The logit leaf reports the mass that adjusts and the mass that faces the choice, both by `(n, z)`,
so their ratio is the adjustment hazard in every cell; the profit leaf reports mean profit, earned on
this period's employment and productivity draw.
"""
function ceh_firm(p = ceh_params)
    z_grid, P_z = productivity(p)
    axes_base = (:n => Discrete(employment_grid(p)), :z => Discrete(z_grid))
    layout = GriddedLayout(axes_base..., :act => Discrete([:keep]))
    full   = GriddedLayout(axes_base..., :act => Discrete([:keep, :adjust]))

    shock  = MarkovStage(layout; axis = :z, transition_matrix = P_z')
    profit = UtilityStage(layout; utility = (; n, z) -> ceh_profit(n, z, p))
    profit = with_moments(profit; mean_profit = at_start((; n, z) -> ceh_profit(n, z, p)))
    decide = LogitChoiceStage(layout, full; axis = :act, ε = p.ε,
                              cost_matrix = reshape([0.0, p.F], 2, 1))      # C[act', keep]
    decide = with_moments(decide;
        adjusting = at_end((; act) -> act == :adjust ? 1.0 : 0.0; by = (:n, :z)),
        choosing  = at_end((; act) -> 1.0; by = (:n, :z)))
    move   = ArgmaxStage(full; axis = :n,
                         reward = (; before, after, act) -> act == :adjust || after == before ? 0.0 : -Inf)
    forget = ForgetfulSumStage(full; axis = :act)
    discount = TimeDiscountingStage(layout; β = 1 / (1 + p.r))

    firm = shock ∘ profit ∘ decide ∘ move ∘ forget ∘ discount
    return moments_at_end(firm; mean_n = :n)
end
