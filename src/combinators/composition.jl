"Specification of a time-ordered composition: the component specs, flattened."
struct ChainStageSpec{Stages<:Tuple} <: AbstractStageSpec
    stages :: Stages
    # The inner constructor keeps the validating outer one below from overwriting the default.
    ChainStageSpec{Stages}(stages) where {Stages<:Tuple} = new{Stages}(stages)
end

function ChainStageSpec(stages::Tuple)
    !isempty(stages) || throw(ArgumentError("ChainStageSpec: a chain needs at least one component."))
    flat = _flatten_chain_specs(stages)
    return ChainStageSpec{typeof(flat)}(flat)
end

components(spec::ChainStageSpec) = spec.stages
tangent_grade(spec::ChainStageSpec) = _worst_grade(map(tangent_grade, spec.stages))

_assert_unique_moment_names(names::Tuple, who::AbstractString) =
    allunique(names) || error("$who: a moment name is emitted more than once; the components emit $names.")

function _flatten_chain_specs(stages::Tuple)
    out = AbstractStageSpec[]
    for s in stages
        s isa AbstractStageSpec || throw(ArgumentError("ChainStageSpec: every component must be an AbstractStageSpec; got $(typeof(s))."))
        s isa ChainStageSpec ? append!(out, s.stages) : push!(out, s)
    end
    return Tuple(out)
end

# Construction #
#--------------#

_no_interiors(components::Tuple) = ntuple(_ -> (;), length(components))

"What a built stage needs to be rebuilt beyond its two layouts: a leaf its menu, a composite its components' interiors."
_component_interior(leaf::AbstractStage) = menu(leaf)

_bundle_between(spec::AbstractStageSpec, l_start, l_end, ::NamedTuple{()}, ::Type{T}) where {T} =
    bundle(spec, l_start, l_end, T)
_bundle_between(spec::AbstractPrimitiveStageSpec, l_start, l_end, ::NamedTuple{()}, ::Type{T}) where {T} =
    bundle(spec, l_start, l_end, T)
_bundle_between(spec::AbstractPrimitiveStageSpec, l_start, l_end, menu::NamedTuple, ::Type{T}) where {T} =
    bundle(spec, l_start, l_end, menu, T)

"""
The built form of a chain: its sub-stages, the `n+1` layouts between them (component `k` runs from
`boundaries[k]` to `boundaries[k+1]`), and each component's interior.
"""
struct ChainStageBuffer{Stages<:Tuple, B<:Tuple, I<:Tuple} <: AbstractStageBuffer
    stages     :: Stages
    boundaries :: B
    interiors  :: I
end

ChainStageBuffer(stages::Tuple, boundaries::Tuple) =
    ChainStageBuffer(stages, boundaries, map(_component_interior, stages))

start_layout(buffer::ChainStageBuffer) = first(buffer.boundaries)
end_layout(buffer::ChainStageBuffer)   = last(buffer.boundaries)

"Stages run one after another in time, as built by `∘`."
struct ChainStage{Spec<:ChainStageSpec, Buffer<:ChainStageBuffer} <: AbstractStage
    spec   :: Spec
    buffer :: Buffer
end

boundaries(chain::ChainStage) = chain.buffer.boundaries

components(chain::ChainStage) = chain.buffer.stages

start_layout(chain::ChainStage) = start_layout(chain.buffer)
end_layout(chain::ChainStage)   = end_layout(chain.buffer)
interiors(chain::ChainStage)    = chain.buffer.interiors

"The chain's components' moments, merged by name; a repeated name is refused at `∘`."
_read_moments(chain::ChainStage) = merge(map(_read_moments, components(chain))...)

_component_interior(chain::ChainStage) =
    (boundaries = boundaries(chain), interiors = interiors(chain))

"One interior boundary moved onto the level a product rebuilds a factor at, where the boundary carries `axis` at the factor's own size."
function _relevel_boundary(l::GriddedLayout, old_start::GriddedLayout, new_start::GriddedLayout,
                           axis::Symbol)
    (axis in axisnames(l) && _axis_size(l, axis) == _axis_size(old_start, axis)) || return l
    i = axis_position(l, axis)
    return _layout(axisnames(l), ntuple(k -> k == i ? new_start.axes[i] : l.axes[k], length(l.axes)),
                   eltype(new_start))
end

"A factor's interior moved onto the level of `axis` that `new_start` names; a leaf's menu is level-free."
_relevelled(menu::NamedTuple, ::GriddedLayout, ::Symbol) = menu
_relevelled(interior::Tuple, new_start::GriddedLayout, axis::Symbol) =
    map(i -> _relevelled(i, new_start, axis), interior)
_relevelled(interior::NamedTuple{(:boundaries, :interiors)}, new_start::GriddedLayout, axis::Symbol) =
    (; boundaries = map(l -> _relevel_boundary(l, first(interior.boundaries), new_start, axis),
                        interior.boundaries),
       interiors = _relevelled(interior.interiors, new_start, axis))

"Build a chain component around the interior as stated: the two ends are the caller's, the joins between them the interior's."
_bundle_between(spec::ChainStageSpec, l_start, l_end, interior::NamedTuple{(:boundaries, :interiors)}, ::Type{T}) where {T} =
    ChainStage(spec, (l_start, interior.boundaries[2:end-1]..., l_end), interior.interiors, T)

"The chain over built components, refusing a leaf in two slots and a moment name emitted twice."
function _chain(spec::ChainStageSpec, stages::Tuple, boundaries::Tuple)
    allunique(map(objectid, stages)) || throw(ArgumentError("∘: one stage fills two slots; build one per slot."))
    _assert_unique_moment_names(_flatmap(s -> (moment_names(s)..., _emitted_names(s, true)...), stages), "∘")
    buf = ChainStageBuffer(stages, boundaries)
    return ChainStage{typeof(spec), typeof(buf)}(spec, buf)
end

function ChainStage(stages::Tuple{AbstractStage, Vararg{AbstractStage}})
    sub_stages = _chain_components(stages)
    return _chain(ChainStageSpec(map(s -> s.spec, sub_stages)), sub_stages, _component_boundaries(sub_stages))
end

ChainStage(stages::Tuple{AbstractStageSpec, Vararg{AbstractStageSpec}}) =
    ChainStage(ChainStageSpec(stages))

ChainStage(::Tuple{}) = throw(ArgumentError("ChainStage: a chain needs at least one component."))
ChainStage(::Tuple)   = error("ChainStage components must be uniformly AbstractStage or AbstractStageSpec")

function _chain_components(stages::Tuple)
    out = AbstractStage[]
    for s in stages
        s isa ChainStage ? append!(out, components(s)) : push!(out, s)
    end
    return Tuple(out)
end

"A composite's components share one eltype and one device."
function _assert_homogeneous(stages::Tuple, who)
    allequal(map(eltype, stages)) || throw(ArgumentError("$who: components must share one eltype; got $(map(eltype, stages))."))
    allequal(map(_stage_device, stages)) || throw(ArgumentError("$who: components must share one device; got $(map(_stage_device, stages))."))
    return nothing
end

"The `n+1` boundaries of built components, asserting adjacency: `k`'s end layout is `k+1`'s start."
function _component_boundaries(stages::Tuple)
    _assert_homogeneous(stages, "ChainStage")
    bounds = (map(start_layout, stages)..., end_layout(last(stages)))
    for (k, s) in enumerate(stages)
        end_layout(s) == bounds[k + 1] || throw(ArgumentError("ChainStage: component $k ends on a layout its successor does not start from.$(_layout_mismatch_hint(end_layout(s), bounds[k + 1]))"))
    end
    return bounds
end

ChainStage(spec::ChainStageSpec) = error("ChainStage(spec) needs layouts; call ChainStage(spec, boundaries) or compose bundled stages with `∘`.")

"Build each component between its own pair of adjacent boundaries."
function ChainStage(spec::ChainStageSpec, boundaries::Tuple,
                    interiors::Tuple=_no_interiors(spec.stages), ::Type{T}=eltype(first(boundaries))) where {T}
    n = length(spec.stages)
    length(boundaries) == n + 1 || throw(ArgumentError("ChainStage: a $n-component chain takes $(n + 1) boundary layouts; got $(length(boundaries))."))
    length(interiors) == n || throw(ArgumentError("ChainStage: one interior per component ($n); got $(length(interiors))."))
    stages = ntuple(k -> _bundle_between(spec.stages[k], boundaries[k], boundaries[k + 1],
                                         interiors[k], T), n)
    return _chain(spec, stages, boundaries)
end

"""
Build a chain from its two end layouts, which must be equal; every boundary is then that layout,
which is the chain no component of which regrids. A component that does is refused where its shapes
become comparable — at construction for a literal source, at the first fill otherwise.
"""
function bundle(spec::ChainStageSpec, l_start::AbstractLayout, l_end::AbstractLayout,
                ::Type{T}=eltype(l_start)) where {T}
    n = length(spec.stages)
    l_start == l_end || throw(ArgumentError("ChainStage: a chain that regrids is not determined by its two ends; pass the interior it reports, or the $(n + 1)-long boundary sequence."))
    return ChainStage(spec, ntuple(_ -> l_start, n + 1), _no_interiors(spec.stages), T)
end

"""
Build a chain between two end layouts around the `interior` that states where its components meet —
`(; boundaries, interiors)`, as a built chain reports through `boundaries` and `interiors`. This is
the form a chain that regrids inside needs, and the form it takes as a factor of a product.
"""
bundle(spec::ChainStageSpec, l_start::AbstractLayout, l_end::AbstractLayout, interior::NamedTuple,
       ::Type{T}=eltype(l_start)) where {T} = _bundle_between(spec, l_start, l_end, interior, T)

# Endpoint accessors #
#--------------------#

V_start_buffer(stage::ChainStage) = V_start_buffer(first(stage.buffer.stages))
Λ_end_buffer(stage::ChainStage)   = Λ_end_buffer(last(stage.buffer.stages))

# Sweeps — a fold over the components #
#-------------------------------------#

backward!(chain::ChainStage, V_end, env; env_changed = nothing) =
    foldr((s, V) -> backward!(s, V, env; env_changed), components(chain); init = V_end)

forward!(chain::ChainStage, Λ_start::AbstractArray) =
    foldl((Λ, s) -> forward!(s, Λ), components(chain); init = Λ_start)

# Composition operators #
#-----------------------#

"""
Time-ordered composition: `a` runs first, the opposite of `Base.∘` on functions. Nested chains
flatten; the moments the operands emit must have distinct names.
"""
Base.:∘(a::AbstractStageSpec, b::AbstractStageSpec) =
    ChainStageSpec(_compose_spec_tuples(a, b))

Base.:∘(a::AbstractStage, b::AbstractStage) = ChainStage((a, b))

_spec_operand(spec::ChainStageSpec)    = spec.stages
_spec_operand(spec::AbstractStageSpec) = (spec,)

_compose_spec_tuples(a::AbstractStageSpec, b::AbstractStageSpec) =
    (_spec_operand(a)..., _spec_operand(b)...)
