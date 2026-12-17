##############################################################################
# Kőszegi and Rabin (2009), "Reference-Dependent Consumption Plans" —        #
# Section IV's two-period consumer and its personal equilibria               #
##############################################################################

# A consumer splits wealth W between two periods, c1 + c2 = W, W known in period 0 or drawn from F
# and learned in period 1. Its period-1 utility is consumption utility m(c1) plus gain-loss on the
# news of that period: c1 against the distribution of c1 its plan led it to expect, and, weighted by
# γ, its new plan for c2 against the distribution of c2 it expected. Gain-loss compares m(c) with m
# at each percentile of the expected distribution, through μ(x) = η·x for a gain and η·λ·x for a
# loss (A3′). Period 2 brings no news, so its utility is m(c2).
#
# The reference point is the plan itself, the distributions of c1 and c2 it induces over W. A plan is
# a personal equilibrium when, against the expectations it induces, the consumer in period 1 follows
# it at every W, and the preferred one has the highest expected utility among them (Definition 1).
#
# The block is one exported stage:
#
#   split — `ArgmaxStage` from W to c2 on a grid of step h, consuming c1 = W − c2 now; its reward
#           reads the utilities the plan leads the consumer to expect from `env`, and V_end = m(c2).
#
# Its policy is the period-1 best response to a plan. That the plan be its own best response is a
# fixed point no stage closes, and the driver closes it by hand. Gain-loss has a kink wherever c1 or
# c2 equals a level the plan expects, and a personal equilibrium sits on those kinks; the W nodes
# are spaced by whole steps of the c2 grid, so every kink falls on a node.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct KRParams
    η     :: Float64 = 1.0      # weight on gain-loss utility
    λ     :: Float64 = 3.0      # loss aversion
    γ     :: Float64 = 0.2      # weight on prospective gain-loss, γ_{1,2}
    h     :: Float64 = 0.001    # step of the c2 grid, a whole fraction of the spacing of W
    c2_lo :: Float64 = 1.5      # range of the c2 grid
    c2_hi :: Float64 = 7.0
end

Base.Broadcast.broadcastable(p::KRParams) = Ref(p)

const kr_params = KRParams()

"Consumption utility m, log."
consumption_utility(c) = log(c)

"The universal gain-loss function under (A3′): η·x for a gain, η·λ·x for a loss."
gain_loss(x, p) = x >= 0 ? p.η * x : p.η * p.λ * x

"""
Gain-loss from consumption utility `mc` when the consumer expected the utilities `m_ref` with
probabilities `f`: the percentile comparison against a degenerate outcome, Σ_k f_k·μ(mc − m_ref[k]).
"""
expected_gain_loss(mc, m_ref, f, p) = sum(f[k] * gain_loss(mc - m_ref[k], p) for k in eachindex(f))

"The env of a plan `(; c1, c2, f)`: the consumption utilities it leads the consumer to expect, and their probabilities."
kr_env(plan) = (; m1 = consumption_utility.(plan.c1), m2 = consumption_utility.(plan.c2), plan.f)


# Household block #
#-----------------#

"""
The period-1 choice `split` from W on the nodes `Ws` to c2, against a plan's `kr_env`: reward m(c1)
plus gain-loss on c1 and γ times gain-loss on c2. Returned with the c2 grid, on which the caller's
V_end = m(c2) is read.
"""
function kr_household(p = kr_params; Ws=[10.0])
    from = GriddedLayout(:wealth => Discrete(Ws))
    to   = GriddedLayout(:wealth => Discrete(p.h .* (round(Int, p.c2_lo / p.h):round(Int, p.c2_hi / p.h))))
    period_1 = function (; before, after, env)
        c1 = before - after
        c1 > 0 || return typemin(Float64)
        m1, m2 = consumption_utility(c1), consumption_utility(after)
        return m1 + expected_gain_loss(m1, env.m1, env.f, p) + p.γ * expected_gain_loss(m2, env.m2, env.f, p)
    end
    split = ArgmaxStage(from, to; axis=:wealth, reward=period_1)
    return (; split, c2s = axis_grid(to, :wealth))
end
