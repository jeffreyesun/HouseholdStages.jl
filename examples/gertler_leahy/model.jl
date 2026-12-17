###########################################################################
# Gertler and Leahy (2008), "A Phillips Curve with an Ss Foundation"       #
###########################################################################

# An intermediate-goods firm sells under CES demand with elasticity ε, produces with labor at
# productivity X, and pays a fixed cost b·X^(ε−1) to change its nominal price. Productivity
# shocks come in bursts: with probability 1 − α a shock arrives and multiplies X by e^ξ, ξ
# uniform with density 1/φ and located so that E[e^((ε−1)ξ)] = 1; otherwise X stays put. The
# firm's state is its normalized price Q = P·X, the log of which a shock moves by ξ. At zero
# inflation a firm keeps Q unless a shock arrives, and then resets to a target Q* if Q has left
# the band [Q_L, Q_H]. Profits and the cost scale with X^(ε−1), so the paper writes the
# normalized value (its eqs. 3.5–3.6)
#
#     v̂(Q) = max{ v(Q), max_Q′ v(Q′) − b },
#     v(Q)  = Q^(−ε)·(Q − W) + β·[ α·v̂(Q) + (1 − α)·E e^((ε−1)ξ)·v̂(Q·e^ξ) ],
#
# with W the real wage and P^(ε−1)·Y = 1. The within-period problem, in time order:
#
#     Shock ∘ Reset ∘ Profit ∘ Discount
#
#   Shock    — `MarkovStage` on `:gap`, the log normalized price. The kernel is
#              α·I + (1 − α)·K, K the uniform shock weighted by e^((ε−1)ξ); the paper's
#              normalization makes K stochastic, so the kernel that values the shock also
#              moves the mass, and Λ is the distribution of normalized prices weighted by
#              X^(ε−1), the measure the price index P^(1−ε) = ∫ Q^(1−ε) X^(ε−1) aggregates.
#   Reset    — `ArgmaxStage` on `:gap`: keeping Q is free, moving to any other Q′ costs b.
#   Profit   — `UtilityStage`: Q^(−ε)·(Q − W), the paper's exact profit (3.2).
#   Discount — `TimeDiscountingStage(β)`.
#
# The real wage, the price level and the Phillips-curve aggregation are the caller's; at
# W = (ε − 1)/ε the frictionless target is Q° = 1, log gap 0.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct GertlerLeahyParams
    β    :: Float64 = 0.99           # quarterly discount factor
    ε    :: Float64 = 11.0           # demand elasticity, a 10 percent markup
    α    :: Float64 = 0.4594         # probability that no productivity shock arrives
    φ    :: Float64 = 0.254          # width of the uniform log-productivity shock
    b    :: Float64 = 0.01           # fixed cost of a price change, relative to output
    W    :: Float64 = 10 / 11        # real wage, (ε − 1)/ε so the target is Q° = 1
    N_x  :: Int     = 141            # log normalized price grid
    x_lo :: Float64 = -0.20
    x_hi :: Float64 = 0.15
end

Base.Broadcast.broadcastable(p::GertlerLeahyParams) = Ref(p)

const gertler_leahy_params = GertlerLeahyParams()


# The productivity shock #
#------------------------#

"The grid of log normalized prices `x = ln Q`."
gap_grid(p = gertler_leahy_params) = collect(range(p.x_lo, p.x_hi; length = p.N_x))

"""
The location `c` of the uniform shock ξ ∈ [c − φ/2, c + φ/2] at which `E[e^((ε−1)ξ)] = 1`.
"""
function shock_center(p = gertler_leahy_params)
    a = (p.ε - 1) * p.φ / 2
    return -log(sinh(a) / a) / (p.ε - 1)
end

"""
The weight `∫ (1/φ)·e^((ε−1)ξ) dξ` over the part of `[l, u]` inside the shock's support.
"""
function weighted_shock_mass(l, u, p = gertler_leahy_params)
    c = shock_center(p)
    l, u = max(l, c - p.φ / 2), min(u, c + p.φ / 2)
    u <= l && return 0.0
    k = p.ε - 1
    return (exp(k * u) - exp(k * l)) / (k * p.φ)
end

"""
The shock kernel `[to, from]` on the gap grid: no shock with probability α, else a move by ξ
with weight `(1/φ)·e^((ε−1)ξ)` integrated over each destination cell. The end cells reach to
±∞, so every column sums to one.
"""
function shock_matrix(p = gertler_leahy_params)
    x = gap_grid(p)
    h = step(range(p.x_lo, p.x_hi; length = p.N_x))
    edges = [-Inf; x[1:end-1] .+ h / 2; Inf]
    K = [weighted_shock_mass(edges[j] - x[i], edges[j+1] - x[i], p) for j in 1:p.N_x, i in 1:p.N_x]
    return p.α .* [i == j ? 1.0 : 0.0 for j in 1:p.N_x, i in 1:p.N_x] .+ (1 - p.α) .* K
end

"The flow profit `Q^(−ε)·(Q − W)` at log normalized price `x`, with `P^(ε−1)·Y = 1`."
gl_profit(x, p = gertler_leahy_params) = exp(-p.ε * x) * (exp(x) - p.W)


# Firm block assembly #
#---------------------#

"""
Build the Gertler–Leahy firm block `Shock ∘ Reset ∘ Profit ∘ Discount` over `gap`, with the
frequency of price change seated on the reset, its chosen gap tabulated, and the price index,
mean gap and gap marginal attached.
"""
function gertler_leahy_firm(p = gertler_leahy_params)
    layout = GriddedLayout(:gap => Discrete(gap_grid(p)))

    shock  = MarkovStage(layout; axis = :gap, transition_matrix = shock_matrix(p))
    M      = [j == i ? 0.0 : -p.b for j in 1:p.N_x, i in 1:p.N_x]        # M[after, before]
    reset  = with_moments(ArgmaxStage(layout; reward = M, axis = :gap);
        freq_change = at_start((; cell) -> cell.destinations != cell.gap ? 1.0 : 0.0),
        gap_chosen  = policy((; gap_next) -> gap_next))
    profit   = UtilityStage(layout; utility = (; gap) -> gl_profit(gap, p))
    discount = TimeDiscountingStage(layout; β = p.β)

    return with_moments(shock ∘ reset ∘ profit ∘ discount;
        price_index = at_end((; gap) -> exp((1 - p.ε) * gap)),
        mean_gap    = at_end(:gap),
        mass_by_gap = at_end(1.0; by = :gap))
end


# Env builder (plain function) #
#------------------------------#

"The env consumed by the block: the real wage, baked into the profit."
gertler_leahy_env(p = gertler_leahy_params) = (; p.W)
