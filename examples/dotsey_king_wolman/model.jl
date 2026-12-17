##########################################################################
# Dotsey, King and Wolman (1999) — state-dependent pricing, random menu costs #
##########################################################################
#
# A monopolistically competitive firm posts a nominal price; inflation `π` erodes its relative price
# `p` by one grid step a period, and an idiosyncratic marginal-cost shock `z` moves its static optimum
# `p*(z) = ε/(ε−1)·z`. Each period it draws a random menu cost and decides whether to reset. The draw
# is the logit noise of a keep-or-reset `LogitChoiceStage`: resetting costs `F` on average with
# dispersion `ξ`, so the probability of resetting is a smooth, increasing function of the value of
# moving the price back toward its target. It is `examples/menu_cost` with its keep-or-reset argmax
# replaced by a logit on an auxiliary `:act` axis:
#
#     Shock ∘ Erosion ∘ Profit ∘ Decide ∘ Reset ∘ Forget ∘ Discount
#   = MarkovStage(:z) ∘ MarkovStage(:price; down-shift) ∘ UtilityStage(profit(p, z))
#     ∘ LogitChoiceStage(:act; keep 0, reset F) ∘ ArgmaxStage(:price; reset is free, keep stays)
#     ∘ ForgetfulSumStage(:act) ∘ TimeDiscountingStage(β)
#
# Partial equilibrium at a fixed inflation rate: the price level and monetary policy are the
# caller's.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct DKWParams
    ε     :: Float64 = 4.0                 # CES demand elasticity ⇒ static markup ε/(ε−1)
    D     :: Float64 = 1.0                 # demand scale
    F     :: Float64 = 0.025               # mean menu cost
    ξ     :: Float64 = 0.005               # logit scale: dispersion of the random menu cost
    r     :: Float64 = 0.04                # discount rate ⇒ β = 1/(1+r)
    π     :: Float64 = 0.03                # inflation: one erosion step per period = log(1+π)
    ρ_z   :: Float64 = 0.90
    σ_z   :: Float64 = 0.03
    N_z   :: Int     = 5
    N_p   :: Int     = 30                  # relative-price grid, log step log(1+π)
    p_lo  :: Float64 = 0.85
end

Base.Broadcast.broadcastable(p::DKWParams) = Ref(p)

const dkw_params = DKWParams()


# Grids, erosion and profit as plain data #
#-----------------------------------------#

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
    ψ = σ * sqrt((n - 1) / (1 - ρ^2))
    return (collect(range(-ψ, ψ; length = n)), P)
end

"Marginal-cost levels and their row-stochastic transition matrix."
function marginal_cost(p = dkw_params)
    log_z, P_z = rouwenhorst(p.ρ_z, p.σ_z, p.N_z)
    return (exp.(log_z), P_z)
end

"Log-spaced relative-price grid whose step is the inflation step `log(1+π)`."
price_grid(p = dkw_params) = exp.(log(p.p_lo) .+ log(1 + p.π) .* (0:p.N_p-1))

"Inflation erosion `K[to, from]`: every price slides down one index; the bottom is absorbing."
erosion_matrix(n) = [to == max(from - 1, 1) ? 1.0 : 0.0 for to in 1:n, from in 1:n]

"Flow profit under CES demand, `D·(p^{1−ε} − z·p^{−ε})`."
dkw_profit(price, z, p = dkw_params) = p.D * (price^(1 - p.ε) - z * price^(-p.ε))

"Static optimum `p*(z) = ε/(ε−1)·z`."
p_star(z, p = dkw_params) = p.ε / (p.ε - 1) * z


# Firm block #
#------------#

"""
Build the Dotsey–King–Wolman firm block
`MarkovStage(:z) ∘ MarkovStage(:price) ∘ UtilityStage ∘ LogitChoiceStage(:act) ∘ ArgmaxStage(:price) ∘ ForgetfulSumStage(:act) ∘ TimeDiscountingStage`.
The logit leaf reports the mass resetting and the mass facing the choice by `(price, z)`. The profit
leaf reports the mean price charged, mean profit and mean marginal cost, on the eroded price and this
period's `z`; the block's end reports the mean posted price, after resets.
"""
function dkw_firm(p = dkw_params)
    z_grid, P_z = marginal_cost(p)
    axes_base = (:price => Discrete(price_grid(p)), :z => Discrete(z_grid))
    layout = GriddedLayout(axes_base..., :act => Discrete([:keep]))
    full   = GriddedLayout(axes_base..., :act => Discrete([:keep, :reset]))

    shock   = MarkovStage(layout; axis = :z, transition_matrix = P_z')
    erosion = MarkovStage(layout; axis = :price, transition_matrix = erosion_matrix(p.N_p))
    profit  = UtilityStage(layout; utility = (; price, z) -> dkw_profit(price, z, p))
    profit  = with_moments(profit;                 # the price charged and the cost it is charged at
        mean_price  = at_start(:price),
        mean_profit = at_start((; price, z) -> dkw_profit(price, z, p)),
        mean_z      = at_start(:z))
    decide  = LogitChoiceStage(layout, full; axis = :act, ε = p.ξ,
                               cost_matrix = reshape([0.0, p.F], 2, 1))      # C[act', keep]
    decide  = with_moments(decide;
        resetting = at_end((; act) -> act == :reset ? 1.0 : 0.0; by = (:price, :z)),
        choosing  = at_end((; act) -> 1.0; by = (:price, :z)))
    reset   = ArgmaxStage(full; axis = :price,
                          reward = (; before, after, act) -> act == :reset || after == before ? 0.0 : -Inf)
    forget  = ForgetfulSumStage(full; axis = :act)
    discount = TimeDiscountingStage(layout; β = 1 / (1 + p.r))

    firm = shock ∘ erosion ∘ profit ∘ decide ∘ reset ∘ forget ∘ discount
    return moments_at_end(firm; mean_posted_price = :price)
end
