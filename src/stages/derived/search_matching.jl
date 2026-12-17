"""
Job search on a two-level `axis` (1 = unemployed, 2 = employed): separation at rate `separation`,
then a [`MixingStage`](@ref) lottery toward employment in which the unemployed choose a job-finding
probability `p` at cost `κ·((1−p)log(1−p) + p)`, `κ = χ/(A·θ)` for `χ = effort_cost_scale`,
`A = matching_efficiency`, `θ = tightness` (default [`FromEnv`](@ref)`(:θ)`); `p*` per cell is the
policy `with_moments(stage; p = policy((; cell) -> cell.θstar; stage = :last))`. A parameter varying
across the layout is a closure of the axes it varies along, `separation` along any axis but `axis`.
"""
function SearchMatchingStage(layout::GriddedLayout; axis::Symbol=:emp,
                             separation, effort_cost_scale, matching_efficiency,
                             tightness=FromEnv(:θ))
    _axis_size(layout, axis) == 2 || throw(ArgumentError("SearchMatchingStage: `$axis` must have two levels, unemployed and employed; got $(_axis_size(layout, axis))."))

    χ, A, θt, δ = Source{:scalar}.((effort_cost_scale, matching_efficiency, tightness, separation))
    κ = RuntimePayload(nt -> _scalar_at(χ, nt, :effort_cost_scale) /
                             (_scalar_at(A, nt, :matching_efficiency) * _scalar_at(θt, nt, :tightness)),
                       Tuple(unique((declared_names(χ)..., declared_names(A)..., declared_names(θt)...))),
                       reads_env(χ) | reads_env(A) | reads_env(θt))

    matching = MixingStage(layout; axis, K_A = [0.0 0.0; 1.0 1.0],   # search succeeds: jump to employed
                           K_B = [1.0 0.0; 0.0 1.0],                # fails: stay (employed columns equal ⇒ degenerate there)
                           cost_scale = κ, cost = _search_effort_cost)

    nδ = declared_names(δ)
    any(in(nδ), (axis, :before, :after)) &&
        error("SearchMatchingStage: `separation` reads $(nδ), but it is itself the transition along `$axis`; vary it along the layout's other axes.")
    sep = RuntimePayload(nt -> (d = _scalar_at(δ, nt, :separation); [one(d) d; zero(d) one(d) - d]), nδ, reads_env(δ))
    return MarkovStage(layout; axis, transition_matrix = sep) ∘ matching
end


# Helpers #
#---------#

"The search-effort cost shape `(1−p)·log(1−p) + p`, `p` held one ulp below 1 inside the log so the slope at 1 is finite and the optimum interior."
_search_effort_cost(p; env) = (1 - p) * log1p(-min(p, one(p) - eps(one(p)))) + p

"One parameter's value at one combination of the names it declares; anything but a `Real` is refused by name, since the stage combines its parameters cell by cell."
function _scalar_at(s::Source{S, Deps}, nt, name) where {S, Deps}
    v = evaluate(s, NamedTuple{Deps}(nt), get(nt, :env, nothing))
    v isa Real && return v
    error("SearchMatchingStage: `$name` resolved to $(typeof(v)); the stage combines its parameters " *
          "cell by cell, so a parameter that varies across the layout is a closure of the axis names " *
          "it varies along, not a layout-shaped array.")
end
