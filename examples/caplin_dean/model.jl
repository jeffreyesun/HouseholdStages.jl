##############################################################################
# Caplin and Dean (2015), "Revealed Preference, Rational Inattention, and     #
# Costly Information Acquisition" — the costly-information decision maker     #
##############################################################################

# A decision maker with a prior μ over finitely many states ω faces a decision problem A, a set of
# actions a with payoffs u(a, ω). It first chooses an attention strategy π, a law of signals γ in each
# state, π(γ | ω), then chooses an action at the posterior each signal leads to. Its gross value is
#
#     G(A, π) = Σ_γ P(γ)·max_a Σ_ω γ(ω)·u(a, ω),    P(γ) = Σ_ω μ(ω)·π(γ | ω),
#
# γ(ω) the posterior μ(ω)·π(γ | ω)/P(γ), and it chooses π to maximise G(A, π) − K(π). The attention
# cost K is a function of the whole strategy, +∞ off the strategies it may take: no functional form
# is assumed, and the paper's results are tests of data against every such K.
#
# The block is four exported stages, in time order:
#
#     Attend ∘ Perceive ∘ Act ∘ Resolve
#
#   Attend   — `ArgmaxStage` on `:strategy`, its reward −K(π), K read from the environment; +∞ rules
#              a strategy out.
#   Perceive — `MarkovStage` on `:signal`, the signal's marginal P(γ) under the strategy.
#   Act      — `ArgmaxStage` on `:action`, at each (strategy, signal), so at each posterior; the state
#              is not yet an axis, so the action cannot read it.
#   Resolve  — `MarkovStage` on `:state`, the state drawn from the posterior γ.
#
# Drawing the signal from its marginal and then the state from the posterior gives the same joint
# law of (ω, γ, a) as the paper's state first and signal second. Backward from u(a, ω) on the end
# cells, Resolve takes each action's expected utility at the posterior, Act its maximum, Perceive the
# average over signals, which is G(A, π), and Attend the maximum of G − K. The set of strategies is
# finite and the caller's; one decision, so no steady state.

using HouseholdStages


# Decision problems and attention strategies #
#--------------------------------------------#

# A problem is a prior `μ` over states and payoffs `u[ω, a]`; a strategy is a matrix `π[γ, ω]`, the
# probability of signal γ in state ω, each column summing to one.

"""
The decision problem of the paper's online Appendix 2, "No Strong Blackwell": two states equally
likely, a = (10, 0), b = (0, 10), c = (7.5, 7.5).
"""
no_strong_blackwell() = (; μ=[0.5, 0.5], u=[10.0 0.0 7.5; 0.0 10.0 7.5])

"""
The decision problems 9 to 12 of the draft's Experiment 3 (its Table 3), two states equally likely:
a = (23, 23) and b = (20, 25), and from problem 10 on a third act c paying more in ω₁ and less in ω₂.
"""
experiment_3() = [(; μ=[0.5, 0.5], u=[23.0 20.0; 23.0 25.0]),
                  (; μ=[0.5, 0.5], u=[23.0 20.0 30.0; 23.0 25.0 10.0]),
                  (; μ=[0.5, 0.5], u=[23.0 20.0 35.0; 23.0 25.0 5.0]),
                  (; μ=[0.5, 0.5], u=[23.0 20.0 40.0; 23.0 25.0 0.0])]

"Two signals, each matching its state with probability `p`."
accurate_signal(p) = [p 1-p; 1-p p]

"The inattentive strategy I: one signal in every state."
inattentive(n_states=2) = ones(1, n_states)

"The posterior over states after signal `γ` of strategy `π`; the prior where γ never comes."
function posterior(π, μ, γ)
    joint = π[γ, :] .* μ
    return sum(joint) > 0 ? joint ./ sum(joint) : μ
end

"`π` with zero-probability signals appended up to `n` signals."
pad_signals(π, n) = [π; zeros(n - size(π, 1), size(π, 2))]


# Decision block assembly #
#-------------------------#

"""
The layout with the given values on each axis. The axes the pass has yet to reach hold one
placeholder value.
"""
cd_layout(; strategy=[0], signal=[0], action=[0], state=[0]) =
    GriddedLayout(:strategy => Discrete(strategy), :signal => Discrete(signal),
                  :action => Discrete(action), :state => Discrete(state))

"""
Build the decision block `Attend ∘ Perceive ∘ Act ∘ Resolve` for `problem` over the finite set
`strategies`, each a matrix π[γ, ω]. The attention cost is read from `env.K`, one entry per strategy
in the order given, +Inf where a strategy may not be taken.
"""
function caplin_dean_household(problem=no_strong_blackwell(), strategies=[accurate_signal(0.75), inattentive()])
    (; μ, u) = problem
    n_γ = maximum(size.(strategies, 1))
    Π = pad_signals.(strategies, n_γ)
    S, Γ, A, Ω = eachindex(Π), 1:n_γ, axes(u, 2), axes(u, 1)

    attended  = cd_layout(; strategy=S)
    perceived = cd_layout(; strategy=S, signal=Γ)
    acted     = cd_layout(; strategy=S, signal=Γ, action=A)
    resolved  = cd_layout(; strategy=S, signal=Γ, action=A, state=Ω)

    attend   = ArgmaxStage(cd_layout(), attended; axis=:strategy, reward=(; env) -> reshape(-env.K, :, 1))
    perceive = MarkovStage(attended, perceived; axis=:signal,
                           transition_matrix=(; strategy) -> reshape(Π[strategy] * μ, :, 1))
    act      = ArgmaxStage(perceived, acted; axis=:action, reward=zeros(length(A), 1))
    resolve  = MarkovStage(acted, resolved; axis=:state,
                           transition_matrix=(; strategy, signal) -> reshape(posterior(Π[strategy], μ, signal), :, 1))
    return attend ∘ perceive ∘ act ∘ resolve
end

"The payoff u(a, ω) on each end cell of `hh`, the value `backward!` starts from."
outcome_utility(hh, problem) = [problem.u[c.state, c.action] for c in cell_array(end_layout(hh))]
