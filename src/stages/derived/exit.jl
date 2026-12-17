# Exit with bequest: a stay-vs-exit choice, a `UtilityStage` paying the bequest on the exit slice, a Markov drop of exiters' mass.

"Exogenous exit at survival rate `survival` (a `Real`, a [`FromEnv`](@ref) or `(; dep…[, env]) -> s`): `V_start = s·V_end + (1−s)·bequest`, `Λ_end = s·Λ_start`."
function ExogenousExit(layout::GriddedLayout; survival, bequest = nothing, exiting::Symbol = :exiting)
    bequest === nothing && _exit_no_bequest("ExogenousExit")
    surv   = Source{:scalar}(survival)
    names  = declared_names(surv)
    sel    = Val(names)
    # The transition column `[s; 1−s]` per dep combination — stay first, `[after, before]` oriented.
    hazard = nt -> (sv = evaluate(surv, _sel(sel, nt), get(nt, :env, nothing));
                    permutedims(hcat(sv, oneunit(sv) - sv)))
    choice = MarkovStage(layout, grow_axis(layout, exiting, 2); axis = exiting,
                         transition_matrix = RuntimePayload(hazard, names, reads_env(surv)))
    return _exit_chain(choice, layout, bequest, exiting, eltype(layout))
end

"Optimal stopping: `V_start = max(V_end, bequest)`, and only the cells with `V_end ≥ bequest` survive."
function EndogenousExit(layout::GriddedLayout; bequest = nothing, exiting::Symbol = :exiting)
    bequest === nothing && _exit_no_bequest("EndogenousExit")
    T = eltype(layout)
    choice = ArgmaxStage(layout, grow_axis(layout, exiting, 2); axis = exiting, reward = zeros(T, 2, 1))
    return _exit_chain(choice, layout, bequest, exiting, T)
end

"Logit exit at scale `ε`: `V_start = ε·log(e^{V_end/ε} + e^{bequest/ε})`, `Λ_end = p_stay·Λ_start` at `p_stay = e^{V_end/ε}/(e^{V_end/ε} + e^{bequest/ε})`."
function LogitEndogenousExit(layout::GriddedLayout; bequest = nothing, ε = 1.0, exiting::Symbol = :exiting)
    bequest === nothing && _exit_no_bequest("LogitEndogenousExit")
    T = eltype(layout)
    choice = LogitChoiceStage(layout, grow_axis(layout, exiting, 2);
                              axis = exiting, cost_matrix = zeros(T, 2, 1), ε = ε)
    return _exit_chain(choice, layout, bequest, exiting, T)
end


# Helpers #
#---------#

_exit_no_bequest(stage) = error(
    "$stage: `bequest` is required (no default). With CRRA σ>1, V<0 and the bliss point is 0, so a " *
    "default bequest of 0 makes the poor prefer death — you must supply the value of death/bequest.")

"The payoff array: `0` on the stay slice of `exiting`, the bequest on the exit slice."
function _exit_bequest_payoff(bequest, layout::GriddedLayout, exiting::Symbol, ::Type{T}) where {T}
    L0  = drop_axis(layout, exiting)
    sf  = ScalarField(bequest, L0, T)
    reads_env(sf.source) && error("exit: `bequest` is seated into a payoff array at construction, so it cannot read `env`.")
    beq = sf.data
    L2  = grow_axis(layout, exiting, 2)
    strat = zeros(T, layout_size(L2))
    selectdim(strat, axis_position(L2, exiting), 2) .= beq
    return strat
end

"The `2 → 1` drop transition `[after, before]`: stay (1) keeps its mass, exit (2) loses it."
_exit_drop_matrix(::Type{T}) where {T} = reshape(T[1, 0], 1, 2)

function _exit_chain(choice, layout::GriddedLayout, bequest, exiting::Symbol, ::Type{T}) where {T}
    L2      = grow_axis(layout, exiting, 2)
    utility = UtilityStage(L2; utility = _exit_bequest_payoff(bequest, layout, exiting, T))
    drop    = MarkovStage(L2, layout; axis = exiting, transition_matrix = _exit_drop_matrix(T))
    return ChainStage((choice, utility, drop))
end
