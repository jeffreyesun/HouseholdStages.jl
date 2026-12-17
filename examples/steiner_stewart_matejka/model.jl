#########################################################################
# Dynamic rational inattention — Steiner, Stewart and Matějka (2017)    #
#########################################################################

# An agent picks one of n discrete actions each period. The payoff of an
# action depends on a persistent payoff state ω that the agent does not see
# for free: it pays a Shannon cost λ per nat of information. Steiner, Stewart
# and Matějka show the optimal dynamic strategy is a dynamic logit,
#
#     P(a | ω, a₋) ∝ p(a | a₋) · exp((u(a, ω) + β·E V(ω′, a)) / λ),
#
# with the default rule p(a | a₋) equal to the choice frequency conditional
# on the history — here, on the previous action a₋. The block is
#
#     StateDraw ∘ Remember ∘ Choice ∘ Flow ∘ Discount
#
# `StateDraw` — `MarkovStage(:omega)`: the payoff state persists with
#               probability ρ and otherwise moves to another state.
# `Remember`  — `MarkovStage(:last)`: copies the action held at the start of
#               the period (the previous action) onto the `:last` axis, so the
#               end-of-period distribution carries the payoff state and the
#               previous and current actions together.
# `Choice`    — `LogitChoiceStage(:action, ε = λ)`: the action axis's origin
#               is the previous action, and the cost
#               C[a, a₋] = −λ·log p(a | a₋) makes exp(−C/λ) the default rule.
# `Flow`      — `UtilityStage`: the payoff u(a, ω) = 1{a = ω}.
# `Discount`  — `TimeDiscountingStage(β)`.
#
# The default rule is read from `env.C`, so the caller can make it consistent
# with behaviour (steady_state.jl) without rebuilding the block.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct SsmParams
    β   :: Float64 = 0.9
    λ   :: Float64 = 0.5      # Shannon cost of information (logit scale)
    ρ   :: Float64 = 0.8      # persistence of the payoff state
    n   :: Int     = 3        # number of actions = number of payoff states
    gain:: Float64 = 1.0      # payoff of matching the action to the state
end

Base.Broadcast.broadcastable(p::SsmParams) = Ref(p)

const ssm_params = SsmParams()


# Plain data #
#------------#

"Column-stochastic `K[to, from]` of the payoff state: stay with probability `ρ`, else move uniformly."
state_transition(p) = [to == from ? p.ρ : (1 - p.ρ) / (p.n - 1) for to in 1:p.n, from in 1:p.n]

"Column-stochastic `K[to, from]` sending every `:last` value to `action`: a deterministic copy."
copy_to(action, n) = [to == action ? 1.0 : 0.0 for to in 1:n, from in 1:n]

"""
Attention cost `C[a, a₋] = −λ·log p(a | a₋)` from a default rule given as `default[a₋, a]`
(rows are previous actions), floored so a never-taken action keeps a finite cost.
"""
attention_cost(default, λ) = permutedims(-λ .* log.(max.(default, 1e-12)))


# Household block #
#-----------------#

"""
Build `StateDraw ∘ Remember ∘ Choice ∘ Flow ∘ Discount` over `(omega, last, action)`, with the
attention cost read from `env.C` and the logit scale from `env.λ`. Moments: the share of periods
that repeat the previous action, the share whose action matches the payoff state, the share whose
payoff state has moved off the previous action, and the share that moves off it yet repeats;
the joint frequencies of consecutive action pairs and the unconditional action share are kept
`by = (:last, :action)` and `by = :action`.
"""
function ssm_household(p = ssm_params)
    layout = GriddedLayout(
        :omega  => Discrete(1:p.n),
        :last   => Discrete(1:p.n),
        :action => Discrete(1:p.n),
    )

    remember = MarkovStage(layout; axis = :last,
                           transition_matrix = (; action) -> copy_to(action, p.n))
    choice   = LogitChoiceStage(layout; axis = :action,
                                cost_matrix = FromEnv(:C), ε = FromEnv(:λ))
    flow     = UtilityStage(layout; utility = (; omega, action) -> p.gain * (action == omega))
    discount = TimeDiscountingStage(layout; β = p.β)
    draw     = MarkovStage(layout; axis = :omega, transition_matrix = state_transition(p))

    hh = draw ∘ remember ∘ choice ∘ flow ∘ discount
    return with_moments(hh;
        repeat_share = at_end((; last, action) -> Float64(last == action)),
        accuracy     = at_end((; omega, action) -> Float64(action == omega)),
        moved_share  = at_end((; omega, last) -> Float64(omega != last)),
        stuck_share  = at_end((; omega, last, action) -> Float64(omega != last && action == last)),
        pair_freq    = at_end(1.0; by = (:last, :action)),
        action_mass  = at_end(1.0; by = :action))
end
