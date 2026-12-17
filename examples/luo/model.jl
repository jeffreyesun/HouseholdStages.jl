##############################################################################
# Luo (2008), "Consumption Dynamics under Information Processing Constraints" #
##############################################################################

# The paper's permanent-income consumer (its Section 2), quarterly. Utility is quadratic,
# u(C) = C − C²/2 with bliss at one, and βR = 1. Its state is permanent income S, wealth plus the
# present value of income, which moves as S' = R(S − C) + Ȳ + ζ'. The consumer does not see S. It
# takes in news about S through a channel of capacity κ bits a quarter (Sims 2003): the entropy of S'
# may fall by at most κ when its signal arrives. Under linear-quadratic-Gaussian assumptions the
# posterior is N(Ŝ, Σ), the signal is S' + ξ' with the noise's variance set by κ, and the perceived
# state Ŝ follows the Kalman filter Ŝ' = (1 − θ)·E[S'] + θ·(S' + ξ'), its gain θ = 1 − 2^(−2κ).
# Certainty equivalence gives consumption on the perceived state, C = (R − 1)/R·Ŝ + Ȳ/R.
#
# The consumer's state is Ŝ: given its signals the truth is N(Ŝ, Σ) with Σ a constant, and its
# utility reads consumption alone. Ŝ is a Markov process of its own, the filter's innovations
# representation: Ŝ' = R(Ŝ − C) + Ȳ + η', the innovation η' = θ·(S' + ξ' − E[S']) white noise of
# variance Ψ − Σ whatever the truth, Ψ = R²Σ + ω² the prior variance of S'. The block carries Ŝ on
# one axis, and the truth on none.
#
# One pass is one quarter, in time order:
#
#     Consume ∘ Learn
#
#   Consume — `ConsumptionSavingsStage` on `:perceived`: consumes C out of Ŝ, carrying Ŝ − C, and
#             discounts the continuation by β = 1/R.
#   Learn   — `MarkovStage` on `:perceived`: the carry earns R, income Ȳ arrives, and the quarter's
#             signal moves the perceived state by η'.
#
# With βR = 1 the perceived state has a unit root, so the block has no stationary distribution:
# only its decision side, the value and the policy, is solved.

using HouseholdStages


# Parameters #
#------------#

# R and the income risk are the paper's welfare calibration (its Section 4): quarterly R = 1.01, and
# Pischke's (1995) individual income, mean $6,929 and standard deviation $2,470, with the bliss point
# set so the local relative risk aversion Ȳ/(1 − Ȳ) is 4. κ = 1 bit is its baseline.
@kwdef struct LuoParams
    R    :: Float64 = 1.01          # gross quarterly return; β = 1/R
    Ȳ    :: Float64 = 0.8           # mean income, the bliss point being one
    ω    :: Float64 = 0.8 * 2470 / 6929   # sd of the innovation ζ to permanent income
    κ    :: Float64 = 1.0           # channel capacity, bits a quarter; Inf is full information
    S_lo :: Float64 = -29.2         # the perceived-state grid, around Ȳ, where C = Ȳ
    S_hi :: Float64 = 20.8          # and below the bliss point's (1 − Ȳ/R)·R/(R − 1) = 21.0
    N_s  :: Int     = 1001
end

Base.Broadcast.broadcastable(p::LuoParams) = Ref(p)

const luo_params = LuoParams()


# The consumer's filter #
#-----------------------#

"""
The steady-state filter at capacity κ bits: the posterior variance Σ, the prior variance Ψ of next
quarter's state, the gain θ, the signal noise's variance and the perceived state's innovation variance.
"""
function luo_filter(p)
    e2κ = 4.0^p.κ                                    # 2^(2κ) with κ in bits
    e2κ > p.R^2 || error("luo_filter: the capacity must exceed log₂R bits, so that Σ is finite; got κ = $(p.κ).")
    Σ = p.ω^2 / (e2κ - p.R^2)
    Ψ = p.R^2 * Σ + p.ω^2
    return (; Σ, Ψ, θ=1 - 1 / e2κ, noise=Σ * Ψ / (Ψ - Σ), innovation=Ψ - Σ)
end

"Normal weights on `grid` at mean `μ` and variance `v`, normalised to sum to one."
function normal_on(grid, μ, v)
    d2 = @. (grid - μ)^2
    w = @. exp(-(d2 - $minimum(d2)) / 2v)           # shifted so a mean off the grid keeps a nonzero sum
    return w ./ sum(w)
end

"""
Normal weights on `grid` of variance `v`, recentred by bisection so that their mean is `μ`: the
grid's ends cut off a tail, which would otherwise pull the mean inward and pay the consumer near an
end a drift it has not saved for.
"""
function normal_with_mean(grid, μ, v)
    lo, hi = μ - 1e4 * sqrt(v), μ + 1e4 * sqrt(v)
    for _ in 1:200
        m = (lo + hi) / 2
        normal_on(grid, m, v)' * grid < μ ? (lo = m) : (hi = m)
    end
    return normal_on(grid, (lo + hi) / 2, v)
end

"""
The `[to, from]` law of next quarter's perceived state given the carry a: N(R·a + Ȳ, Ψ − Σ) on the
grid, the budget and the filter's innovation in one draw.
"""
learning_matrix(carries, grid, p, f) = stack(normal_with_mean(grid, p.R * a + p.Ȳ, f.innovation) for a in carries)


# Consumer block assembly #
#-------------------------#

"""
Build the Luo consumer block `Consume ∘ Learn` over the perceived state at the capacity in `p`, with
the consumption policy tabulated as `consumption`. The carry has its own grid, (Ŝ-grid − Ȳ)/R, so that
R·a + Ȳ falls on a node and the lowest Ŝ can still consume.
"""
function luo_household(p=luo_params)
    grid = collect(axisvalues(GriddedContinuous(p.S_lo, p.S_hi, p.N_s)))
    layout = GriddedLayout(:perceived => GriddedContinuous(grid))
    carried = GriddedLayout(:perceived => GriddedContinuous((grid .- p.Ȳ) ./ p.R))
    consume = ConsumptionSavingsStage(layout, carried; axis=:perceived, β=1 / p.R, utility=(; c) -> c - c^2 / 2)
    consume = with_moments(consume; consumption=policy(consumption(; axis=:perceived)))
    learn = MarkovStage(carried, layout; axis=:perceived,
        transition_matrix=learning_matrix(axis_grid(carried, :perceived), grid, p, luo_filter(p)))
    return consume ∘ learn
end
