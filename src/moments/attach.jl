# Moments attachment — the user-facing router #
#=============================================#

"""Attach moments to `stage`, routing each to the boundary it names and rebuilding the stage with them
seated on the leaf that produces them; the operand is left as it was. A leaf takes every entry, a
chain routes `at_start` to its first component and `at_end` to its last, a product routes every
entry into every factor. `moments_at_end` and `moments_at_start` take bare integrands.
"""
function with_moments(stage::AbstractStage; kwargs...)
    added = NamedTuple(kwargs)
    !isempty(added) || throw(ArgumentError("with_moments: the menu is empty."))
    all(m -> m isa MomentSpec, values(added)) || throw(ArgumentError("with_moments: every moment must be an `at_start(…)`, an `at_end(…)` or an `integrand(…)`."))
    dup = intersect((moment_names(stage)..., _emitted_names(stage, true)...), keys(added))
    isempty(dup) || throw(ArgumentError("with_moments: moment name(s) $(Tuple(dup)) already attached to this stage."))
    return _rebuild(stage, stage.spec, eltype(stage), _routed(stage, added))
end

"`with_moments` with every value a bare integrand attached `at_end`."
moments_at_end(stage::AbstractStage; kwargs...) =
    with_moments(stage; map(at_end, NamedTuple(kwargs))...)

"`with_moments` with every value a bare integrand attached `at_start`."
moments_at_start(stage::AbstractStage; kwargs...) =
    with_moments(stage; map(at_start, NamedTuple(kwargs))...)

# Routing — the interior a rebuild carries #
#------------------------------------------#

_routed(leaf::AbstractStage, added::NamedTuple) = merge(menu(leaf), added)

function _routed(chain::ChainStage, added::NamedTuple)
    stages = components(chain)
    starts = _filter_nt(m -> m.side === :start, added)
    ends   = _filter_nt(m -> m.side === :end,   added)
    interiors = ntuple(length(stages)) do k
        mine = merge(k == 1 ? starts : (;), k == length(stages) ? ends : (;))
        isempty(mine) ? _component_interior(stages[k]) : _routed(stages[k], mine)
    end
    return (; boundaries = boundaries(chain), interiors)
end

_routed(stage::ProductStage, added::NamedTuple) = map(f -> _routed(f, added), components(stage))
