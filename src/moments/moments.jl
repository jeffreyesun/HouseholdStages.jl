# Moments — ⟨y, Λ⟩ on the Sources backbone #
#==========================================#

"One moment: an integrand paired with the distribution at `side`, integrated over every axis but `by`; `fiber` names the axis of a rank-1 integrand; a `tabulated` one is an integrand left unpaired, over every axis."
struct MomentSpec{F, By<:Tuple}
    integrand :: F
    side      :: Symbol
    by        :: By
    fiber     :: Union{Nothing, Symbol}
    tabulated :: Bool
end

"A moment paired with the distribution entering its stage; a `Symbol` `integrand` names an axis, `by` the axes the value keeps, `fiber` the axis a rank-1 integrand runs along."
at_start(integrand; by = (), fiber = nothing) =
    MomentSpec(Source{:scalar}(_read_axis(integrand)), :start, _by_tuple(by), fiber, false)

"The same, paired with the distribution leaving its stage."
at_end(integrand; by = (), fiber = nothing) =
    MomentSpec(Source{:scalar}(_read_axis(integrand)), :end, _by_tuple(by), fiber, false)

"""An integrand tabulated over its stage's start layout and read with `integrands` instead of paired; a chain
routes it to its first component, or with `stage = :last` to its last, as it routes `at_start` and `at_end`."""
function integrand(f; stage = :first)
    stage in (:first, :last) || throw(ArgumentError("integrand: `stage` is `:first` or `:last`; got `$(repr(stage))`."))
    return MomentSpec(Source{:scalar}(_read_axis(f)), stage === :first ? :start : :end, (), nothing, true)
end
const policy = integrand

_by_tuple(by::Symbol) = (by,)
_by_tuple(by)         = Tuple(by)

_read_axis(s::Symbol) = RuntimePayload{(s,), false}(nt -> nt[s])
_read_axis(f)         = f

_moment_layout(m::MomentSpec, start_layout, end_layout) = m.side === :start || m.tabulated ? start_layout : end_layout

"The axes a moment's value keeps, its `by`; an integrand keeps every axis of its layout."
_kept_axes(m::MomentSpec, layout) = m.tabulated ? axisnames(layout) : m.by

# The cell context #
#------------------#

"""The payload a `cell`- or `<axis>_next`-reading integrand is wrapped in: `cell.<axis>` is the index along
that axis, `cell.V_end` the boundary value the last sweep ran at, `cell.<name>` a persisted array as stored.
"""
struct CellReader{Deps, Axes, Ops, S} <: Function
    integrand :: S
end

CellReader{Deps, Axes, Ops}(integrand::S) where {Deps, Axes, Ops, S} =
    CellReader{Deps, Axes, Ops, S}(integrand)

_cell(::CellReader{Deps, Axes, Ops}, vals::NamedTuple) where {Deps, Axes, Ops} =
    merge(NamedTuple{Axes}(Tuple(vals.cell_index)), NamedTuple{Ops}(vals))

(r::CellReader{Deps})(vals::NamedTuple) where {Deps} =
    evaluate(r.integrand, NamedTuple{Deps}(merge(vals, (cell = _cell(r, vals),))),
             get(vals, :env, nothing))

_dep_closure(p::RuntimePayload{Names, Env, <:CellReader}) where {Names, Env} =
    _dep_closure(p.f.integrand)

"The seated field of a moment: an integrand of axes and `env` alone builds its compact field; one reading `cell` or `<axis>_next` gets a full-size buffer over a [`CellReader`](@ref)."
function moment_field(m::MomentSpec, stage::AbstractStage)
    T = eltype(stage)
    start_layout, end_layout = HouseholdStages.start_layout(stage), HouseholdStages.end_layout(stage)
    layout = _moment_layout(m, start_layout, end_layout)
    m.fiber === nothing ||
        error("moment: `fiber = :$(m.fiber)` declares a rank-1 integrand, and a moment pairs a rank-0 one against the measure; declare a rank-0 integrand, or read the fiber outside a moment.")
    next = filter(in(declared_names(m.integrand)), keys(next_position(stage)))
    deps = declared_deps(m.integrand, layout; reserved = (:cell, next...))  # every keyword is an axis, `cell`, `<axis>_next` or `env`, or errors by name
    :cell in declared_names(m.integrand) || !isempty(next) || return ScalarField(m.integrand, layout, T)
    m.side === :start || m.tabulated || throw(ArgumentError("moment: an integrand reading `cell` or `<axis>_next` reads the layout entering the stage; declare it with `at_start`."))
    m.tabulated || start_layout == end_layout || throw(ArgumentError("moment: $(nameof(typeof(stage))) regrids, so neither `cell` nor `<axis>_next` is read in a moment on it: the cell an integrand reads is not the cell its `V_end` lies on; read the persisted array outside a moment."))
    names  = axisnames(layout)
    shadow = filter(in(names), keys(persisted(stage)))
    isempty(shadow) || error("moment: $(nameof(typeof(stage))) persists $(shadow), which `cell` already carries as an axis index; rename the axis, or read the array outside a moment.")
    ops    = ((start_layout == end_layout ? (:V_end,) : ())..., keys(persisted(stage))...)   # `V_end` lies on another grid where the stage regrids
    reader = CellReader{declared_names(m.integrand), names, ops}(m.integrand)
    source = Source{:scalar}(RuntimePayload(reader, (deps..., next..., :cell_index, ops...), reads_env(m.integrand)))
    data   = _nanfill!(Array{T}(undef, layout_size(layout)))
    grids  = merge(_layout_grids(layout, deps), (cell_index = CartesianIndices(layout_size(layout)),))
    return Field{:scalar, ()}(source, data, grids, identity, T)
end

"Whether a seated field's integrand reads `cell`, and so needs the `V_end` its sweep ran at retained."
_reads_cell(field::ScalarField) = _reads_cell(field.source.payload)
_reads_cell(p::RuntimePayload)  = _reads_cell(p.f)
_reads_cell(::CellReader)       = true
_reads_cell(::Any)              = false

"The pairing target: the `by` axes at full size, every other at 1, so `sum!` reduces into it; `NaN` until the first pairing."
function moment_value(m::MomentSpec, layout, ::Type{T}) where {T}
    by = _kept_axes(m, layout)
    allunique(by) || throw(ArgumentError("moment: `by` names an axis more than once, $(by)."))
    foreach(b -> axis_position(layout, b), by)           # every `by` axis is on the layout, or errors
    names = axisnames(layout)
    return _nanfill!(Array{T}(undef, ntuple(i -> names[i] in by ? _axis_size(layout, names[i]) : 1, length(names))))
end

"The env keys a moment's integrand reads; a menu's are its moments'."
env_keys(m::MomentSpec)  = env_keys(m.integrand)
env_keys(nt::NamedTuple) = _flatmap(env_keys, values(nt))

"Seat an integrand: a compact field refills as `refill!` decides, a `cell` one fills full size against the `operands` it reads."
seat!(field::ScalarField, ::Nothing, env, env_changed) = refill!(field, env; env_changed)
seat!(field::ScalarField, operands::NamedTuple, env, _) = _fill!(field, env, NamedTuple{declared_names(field.source)}(merge(field.grids, operands)))

pair!(value::AbstractArray, field, Λ) = sum!(value, field.data .* Λ)

"A paired value as a host value: a scalar for `by = ()`, else the array over the `by` axes in `by` order."
host_value(v::AbstractArray, ::Tuple{}, layout) = only(Array(v))
function host_value(v::AbstractArray, by::Tuple, layout)
    kept = collect(map(b -> axis_position(layout, b), by))
    over = dropdims(Array(v); dims = Tuple(setdiff(1:ndims(v), kept)))   # the kept axes, in layout order
    return permutedims(over, invperm(sortperm(kept)))
end

"`filter` over a `NamedTuple`, which `Base` has only from Julia 1.11."
_filter_nt(f, nt::NamedTuple) = NamedTuple{Tuple(k for k in keys(nt) if f(nt[k]))}(Tuple(v for v in values(nt) if f(v)))

"""One entry per moment of `menu`, seated on the built leaf `stage`: the moment, the layout its side
names, the `V_end` buffer retained for a `cell` integrand, its field and its pairing target.
"""
function seed_moments(menu::NamedTuple, stage::AbstractStage)
    T = eltype(stage)
    return map(menu) do m
        layout = _moment_layout(m, start_layout(stage), end_layout(stage))
        field  = moment_field(m, stage)
        (; moment = m, layout, field, value = moment_value(m, layout, T),
           retained = _reads_cell(field) ? _nanfill!(Array{T}(undef, layout_size(end_layout(stage)))) : nothing)
    end
end

"The moments seated on a leaf, as the `MomentSpec`s they were attached with."
menu(stage::AbstractStage) = map(e -> e.moment, stage.moments)

"Retain `V_end` for the moments reading `cell`."
retain_V_end!(moments::NamedTuple, V_end) = foreach(e -> _retain!(e.retained, V_end), values(moments))
_retain!(::Nothing, V_end) = nothing
_retain!(buffer::AbstractArray{T}, V_end::AbstractArray{T}) where {T} = (copyto!(buffer, V_end); nothing)
_retain!(buffer::AbstractArray, V_end::AbstractArray) =
    error("moment: a `cell` integrand retains `V_end` at $(eltype(buffer)), but the boundary field carries $(eltype(V_end)); rebuild the stage at that eltype with `with_eltype`.")

_cell_operands(::AbstractStage, ::Nothing) = nothing
_cell_operands(stage::AbstractStage, retained) = merge((; V_end = retained), persisted(stage), next_position(stage))

"`<axis>_next`, the position along its operative axis a leaf lands each cell at, where its kernel stores one; `(;)` where the kernel spreads a cell's mass."
next_position(stage::AbstractStage) = _next_position(destinations(stage.kernel), stage.kernel, end_layout(stage))
_next_position(::Nothing, _, _) = (;)
function _next_position(landing::AbstractArray, kernel, layout::GriddedLayout)
    dim = operative_dim(kernel)
    return NamedTuple{(Symbol(axisnames(layout)[dim], :_next),)}((_value_at(landing, axisvalues(layout.axes[dim])),))
end

_value_at(landing::AbstractArray{<:Integer}, grid) = Broadcast.broadcasted(getindex, Ref(grid), landing)   # an integer landing indexes the end grid
_value_at(landing::AbstractArray, grid) = landing

"Evaluate every moment `stage` emits in `forward!`'s order, the stage swept both ways at `env`; an integrand of `env` alone refills when `env` differs from the one it last filled at, or as `env_changed` overrides (`refill!`)."
function compute_moments!(stage::AbstractStage, Λ_start, env = nothing; env_changed = nothing)
    env !== nothing || isempty(effective_env_slice(stage)) || throw(ArgumentError("compute_moments!: this stage reads `env`, so its integrands cannot be seated without one."))
    isempty(components(stage)) ||
        return foldl((Λ, c) -> compute_moments!(c, Λ, env; env_changed), components(stage); init = Λ_start)
    for e in stage.moments
        seat!(e.field, _cell_operands(stage, e.retained), env, env_changed)
        e.moment.tabulated ? (e.value .= e.field.data) :   # an integrand is its seated field, broadcast to full size
                             pair!(e.value, e.field, e.moment.side === :start ? Λ_start : Λ_end_buffer(stage))
    end
    return Λ_end_buffer(stage)
end

"The names of the moments a stage emits, or with `tabulated` its integrands, in order: a leaf's own, a composite's components' each once."
_emitted_names(stage::AbstractStage, tabulated::Bool) =
    isempty(components(stage)) ? keys(_filter_nt(e -> e.moment.tabulated == tabulated, stage.moments)) :
                                 Tuple(unique(_flatmap(c -> _emitted_names(c, tabulated), components(stage))))
moment_names(stage::AbstractStage) = _emitted_names(stage, false)

"Every moment or integrand a stage emits as `name => (by, tabulated)`, one entry per emitting leaf."
_moment_bys(stage::AbstractStage) =
    isempty(components(stage)) ? Tuple(n => (_kept_axes(e.moment, e.layout), e.moment.tabulated) for (n, e) in pairs(stage.moments)) :
                                 _flatmap(_moment_bys, components(stage))

"The env keys a stage's moments read, over every leaf."
_moment_env_keys(stage::AbstractStage) =
    isempty(components(stage)) ? env_keys(menu(stage)) : _flatmap(_moment_env_keys, components(stage))

"Each moment or integrand a leaf holds as `name => (; value, by)`, the value as last paired or tabulated, on the host."
_read_moments(stage::AbstractStage) =
    map(e -> (; value = host_value(e.value, _kept_axes(e.moment, e.layout), e.layout), by = _kept_axes(e.moment, e.layout)), stage.moments)

"The moments a stage holds, keyed by name, as host values; `(;)` when it emits none."
moments(stage::AbstractStage) = map(r -> r.value, NamedTuple{moment_names(stage)}(_read_moments(stage)))

"The integrands a stage holds, keyed by name, as host arrays over the start layout of the leaf each is seated on."
integrands(stage::AbstractStage) = map(r -> r.value, NamedTuple{_emitted_names(stage, true)}(_read_moments(stage)))
const policies = integrands
