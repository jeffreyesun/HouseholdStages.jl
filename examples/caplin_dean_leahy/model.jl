##############################################################################
# Caplin, Dean and Leahy (2019), "Rational Inattention, Optimal Consideration #
# Sets, and Stochastic Choice" — the Shannon decision maker                   #
##############################################################################

# A decision maker with a prior μ over finitely many states ω chooses one of the actions a, whose
# payoffs u(a, ω) depend on the state, after learning about the state at a Shannon cost: λ times the
# mutual information between state and action. The paper's Section 2 reduces the optimum to the
# unconditional probabilities P(a). Given them, choice in each state is the logit
#
#     P(a | ω) = P(a)·e^{u(a,ω)/λ} / Σ_b P(b)·e^{u(b,ω)/λ},                                    (2)
#
# and P is optimal if and only if, for every action,
#
#     Σ_ω μ(ω)·e^{u(a,ω)/λ} / Σ_b P(b)·e^{u(b,ω)/λ} ≤ 1,  with equality where P(a) > 0.       (3)
#
# The actions with P(a) > 0 are the consideration set; the rest are never chosen. P itself is found
# by the Blahut–Arimoto step of Section 2.2: choose by (2) under the current P, then set P(a) to the
# share of the prior choosing a.
#
# The block is one exported stage, in time order:
#
#   Choose — `LogitChoiceStage` on `:action` at scale λ, its cost −λ·log P(a), +Inf where P(a) = 0.
#            Its backward pass is V(ω) = λ·log Σ_a P(a)·e^{u(a,ω)/λ}, the denominator of (2) and (3);
#            its forward pass sends a state's mass to the actions by (2).
#
# P is read from the environment. The driver iterates the Blahut–Arimoto step through the block's
# own `forward!` from the prior, as `discrete_ri` reads its choice probabilities, and checks (3) on
# the block's own V. One decision, no savings problem: no steady state.

using HouseholdStages


# Parameters #
#------------#

# The paper's Example 1 (its Section 3.1.2): M alternatives, one of which is good, the prior that
# alternative k is the good one proportional to β^{k−1}. Its Figure 1 sets β = 0.8 and λ to 1, 0.5,
# 0.4 and 0.2.
@kwdef struct CDLParams
    M   :: Int     = 10                 # alternatives, and states: in state k alternative k is good
    β   :: Float64 = 0.8                # the prior's geometric decay
    u_G :: Float64 = 1.0                # utility of the good alternative
    u_B :: Float64 = 0.0                # utility of a bad one
    λ   :: Float64 = 1.0                # the Shannon cost: λ per nat of information
end

Base.Broadcast.broadcastable(p::CDLParams) = Ref(p)

const cdl_params = CDLParams()

"""
Consumer Problem 1 (the paper's Section 3.1) at `p`: the prior `μ` over which alternative is good and
the payoffs `u[ω, a]`, `u_G` where alternative a is the good one and `u_B` elsewhere.
"""
function find_the_good(p=cdl_params)
    μ = p.β .^ (0:p.M-1)
    u = [a == ω ? p.u_G : p.u_B for ω in 1:p.M, a in 1:p.M]
    return (; μ=μ ./ sum(μ), u)
end

"""
Example 2 (Section 3.2.1), an independent consumption problem: a₁ pays 5.5 for sure, a₂ … a₆ each 10
or 0 with probability ½, independently. A state is the five risky payoffs, 32 states equally likely.
"""
function independent_valuations()
    risky  = vec(collect(Iterators.product(ntuple(_ -> (0.0, 10.0), 5)...)))
    u = [a == 1 ? 5.5 : ω[a-1] for ω in risky, a in 1:6]
    return (; μ=fill(1 / length(risky), length(risky)), u)
end

"Example 3 (Section 3.3.3), the paper's Table 1: a, b and c in two states equally likely."
correlated_valuations() = (; μ=[0.5, 0.5], u=[5.0 6.0 0.0; 5.0 0.0 15.0])


# Decision block assembly #
#-------------------------#

"""
Build the Shannon decision block for `problem`: a `LogitChoiceStage` from each state to the actions at
scale `env.λ`, its cost −λ·log P(a) read from `env.P`, +Inf where P(a) = 0. The start layout carries
one placeholder action.
"""
function cdl_household(p=cdl_params; problem=find_the_good(p))
    states, actions = axes(problem.u)
    start  = GriddedLayout(:omega => Discrete(collect(states)), :action => Discrete([0]))
    chosen = GriddedLayout(:omega => Discrete(collect(states)), :action => Discrete(collect(actions)))
    return LogitChoiceStage(start, chosen; axis=:action, ε=FromEnv(:λ),
                            cost_matrix=(; env) -> reshape(-env.λ .* log.(env.P), :, 1))
end
