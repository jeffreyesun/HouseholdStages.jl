# Field — one array on a layout, filled from one source #
#=======================================================#
# A field is an array, the `Source` every fill comes from, and the grids that name the array's
# dimensions. It is memoized: filled once at build when its source is env-free; when the source
# reads `env`, refilled by `refill!` on its first use and whenever what it reads of `env` differs from
# what its last fill read, a copy of which it keeps. No source is evaluated inside a solve.
#
# A scalar field's array is full layout rank, size 1 on every axis its source does not name, so it
# broadcasts against the gridded `V`/`Λ` as it stands. A matrix field's array is the compact
# `(n_after, n_before, dep…)` storage its kernels slice, with stored fibers `[after, before]`:
# destination first. The stored fiber shape comes from the stage's two boundary layouts; one
# `dep_layout` argument describes the dep axes at both ends.

"""One array on a layout, filled from one `Source`: `grids` are the coordinate grids a cellwise fill
broadcasts over, at the array's rank; `Dims` places a matrix field's compact array on the layout,
operative axis first, and is `()` for a scalar field.
"""
mutable struct Field{Shape, Dims, S, A, G <: NamedTuple, To, T}
    source :: S        # `reads_env` on it decides whether the field ever refills
    data   :: A        # the values: an array, or a bare scalar (a constant, or an open `FromEnv` slot)
    grids  :: G
    to     :: To       # where a refill lands: `identity` in place, or an adaptor onto a device
    filled_at :: Any   # a copy of what of `env` the last fill read; `Unfilled()` until one succeeds
end

"The `filled_at` of a field with no completed fill: equal to no env."
struct Unfilled end

const ScalarField = Field{:scalar}
const MatrixField = Field{:matrix}

"`slot` declares the data slot's type where a resolved shape is not yet known."
Field{Shape, Dims}(source::S, data, grids::G, to::To, ::Type{T};
                   slot::Type = typeof(data)) where {Shape, Dims, S, G, To, T} =
    Field{Shape, Dims, S, slot, G, To, T}(source, data, grids, to, Unfilled())

Base.eltype(::Field{Shape, Dims, S, A, G, To, T}) where {Shape, Dims, S, A, G, To, T} = T

operative_dim(::MatrixField{Dims}) where {Dims} = first(Dims)

dep_dims(::MatrixField{Dims}) where {Dims} = Base.tail(Dims)

_seat_payoff(::Type{T}, x::Real) where {T} = T(x)
_seat_payoff(::Type{T}, x::AbstractArray{<:Real}) where {T} = convert(AbstractArray{T}, x)
_seat_payoff(::Type, x) = x

_nanfill!(A::AbstractArray) = fill!(A, eltype(A) <: Integer ? zero(eltype(A)) : NaN)

# Construction #
#--------------#

_reshape_singleton(v, k::Int, ::Val{N}) where {N} =
    reshape(v, ntuple(i -> i == k ? length(v) : 1, Val(N)))

_layout_grids(dep_layout::GriddedLayout, deps::Tuple) =
    NamedTuple{deps}(map(a -> _reshape_singleton(collect(axis_grid(dep_layout, a)),
                                                 axis_position(dep_layout, a), Val(naxes(dep_layout))), deps))

"The dep grids at dims 3 up, preceded for a `pairwise` source by the `after` and `before` grids at dims 1 and 2."
function _compact_grids(pairwise::Bool, deps::Tuple, axis::Symbol,
                        start_layout::GriddedLayout, end_layout::GriddedLayout)
    n  = 2 + length(deps)
    dg = map((a, p) -> _reshape_singleton(collect(axis_grid(start_layout, a)), p, Val(n)),
             deps, ntuple(k -> 2 + k, length(deps)))
    pairwise || return NamedTuple{deps}(dg)
    return NamedTuple{(:after, :before, deps...)}((
        _reshape_singleton(collect(axis_grid(end_layout, axis)), 1, Val(n)),
        _reshape_singleton(collect(axis_grid(start_layout, axis)), 2, Val(n)), dg...))
end

"""
A `ScalarField` over `source` on `dep_layout` at eltype `T`: a closure gets a full-rank buffer, size 1
off its dep axes; a scalar rides bare and an array constant as it stands. A source reading `env` is
left NaN for `refill!`; any other is filled here, once.
"""
function ScalarField(source, dep_layout::GriddedLayout, ::Type{T} = Float64) where {T}
    src = Source{:scalar}(source)
    if src.payload isa Function                     # a closure fills per cell; a constant rides as data
        deps  = declared_deps(src, dep_layout)
        names = axisnames(dep_layout)
        data  = Array{T}(undef, ntuple(d -> names[d] in deps ? _axis_size(dep_layout, names[d]) : 1, length(names)))
        sf    = Field{:scalar, ()}(src, data, _layout_grids(dep_layout, deps), identity, T)
        reads_env(src) ? _nanfill!(data) : _fill!(sf, nothing)   # the first `backward!` fills an env-dependent field
        return sf
    elseif reads_env(src)                           # FromEnv: shape unknown ⇒ an open slot, `Any` so any resolved shape fits
        return Field{:scalar, ()}(src, T(NaN), (;), identity, T; slot = Any)
    else                                            # scalar / array constant: value and source both at T
        d = _seat_payoff(T, resolve(src.payload, nothing))
        return Field{:scalar, ()}(Source{:scalar, declared_names(src), false}(d), d, (;), identity, T)
    end
end

allocate_field(::Type{T}, n_out::Int, n_in::Int, dep_layout::GriddedLayout, deps) where {T} =
    zeros(T, n_out, n_in, map(a -> _axis_size(dep_layout, a), deps)...)

"""
A matrix field on `axis` from a matrix `source` at eltype `T`: the declared names are checked against
the layout, a pairwise payoff's `after` and `before` grids laid at dims 1 and 2. A source reading
`env` waits for `refill!`; an env-free one is filled here, once.
"""
function matrix_field(::Type{T}, start_layout::GriddedLayout, end_layout::GriddedLayout,
                      axis::Symbol, source::Source{:matrix}) where {T}
    n_start, n_end = operative_sizes(start_layout, end_layout, axis)
    names = declared_names(source)
    deps  = declared_deps(source, start_layout; reserved = (:before, :after))
    data  = allocate_field(T, n_end, n_start, start_layout, deps)
    fill!(data, T <: Integer ? zero(T) : NaN)
    src   = reads_env(source) || source.payload isa Function ? source :   # a constant payload is stored at T: the block holds one float type
            Source{:matrix, names, false}(_seat_payoff(T, source.payload))
    grids = _compact_grids(:before in names || :after in names, deps, axis, start_layout, end_layout)
    dims  = (axis_position(start_layout, axis), map(a -> axis_position(start_layout, a), deps)...)
    mf    = Field{:matrix, dims}(src, data, grids, identity, T)
    reads_env(src) || _fill!(mf, nothing)
    return mf
end

"A matrix field over already-seated values; nothing refills it."
MatrixField(data::AbstractArray, operative_dim::Int, dep_dims::Tuple) =
    Field{:matrix, (operative_dim, dep_dims...)}(Source{:matrix}(data), data, (;), identity, eltype(data))

# The fills #
#-----------#

"""Refill a field whose source reads `env` when what it reads differs, by type or `isequal` value, from
what its last fill read, and always when it has never filled; whether it filled. `env_changed = true` forces
the fill and `false` skips it, unless the field has never filled. A fill records a copy of what it read, so
each field holds its own copy of any array in `env`, and the comparison costs time in its size; a type whose
`isequal` ignores a difference hides that difference from the comparison.
"""
function refill!(f::Field, env; env_changed::Union{Nothing, Bool} = nothing)
    reads_env(f.source) || return false
    filled = !(f.filled_at isa Unfilled)
    filled && env_changed === false && return false
    read = _env_read(f.source, env)
    filled && env_changed === nothing && _same_env(f.filled_at, read) && return false
    f.filled_at = Unfilled()                        # a fill that throws leaves the field unfilled, not trusted
    _fill!(f, env)
    f.filled_at = isbits(read) ? read : deepcopy(read)
    return true
end

"What of `env` a source reads: a bare `FromEnv`'s value, else the whole env."
_env_read(s::Source{Shape, Deps, true, FromEnv}, env) where {Shape, Deps} = resolve(s.payload, env)
_env_read(::Source, env) = env

"Whether `env` is what a field last read: the same type and `isequal`, so a Dual never equals its primal."
_same_env(last, env) = typeof(last) === typeof(env) && isequal(last, env)

"""Fill `f` from its source at `env`: a matrix field with no `after` grid copies one block per dep
combination, a closure fills cellwise over `grids`, and a constant or `env` lookup is seated whole.
"""
function _fill!(f::Field{Shape}, env, grids::NamedTuple = f.grids) where {Shape}
    if Shape === :matrix && !(:after in keys(f.grids))
        _block_fill!(f, env)
    elseif f.source.payload isa Function
        _cell_fill!(f, env, grids)
    else
        f.data = adapt(f.to, _seat_payoff(eltype(f), resolve(f.source.payload, env)))
    end
    return f
end

"""A source's evaluation as a function of positional dep values in `names` order, so a cellwise fill is
one broadcast; a struct rather than a closure so that `Adapt` reaches the arrays `env` carries.
"""
struct CellFill{names, S, E} <: Function
    source :: S
    env    :: E
end

CellFill(source::S, env::E, ::Val{names}) where {S, E, names} = CellFill{names, S, E}(source, env)

Adapt.adapt_structure(to, c::CellFill{names}) where {names} =
    CellFill(adapt(to, c.source), adapt(to, c.env), Val(names))

@inline (c::CellFill{names})(vals::Vararg{Any, K}) where {names, K} =
    evaluate(c.source, NamedTuple{names}(vals), c.env)

_cell_of(f::Field, env, grids::NamedTuple) = CellFill(f.source, env, Val(keys(grids)))

_broadcast_fill!(dest, g, grids::NamedTuple) =
    isempty(grids) ? fill!(dest, g()) : (dest .= g.(values(grids)...))

"Whether `x` crosses into a device kernel by value: isbits, or an array of isbits eltype."
_crosses(x)                           = isbits(x)
_crosses(x::AbstractArray)            = isbitstype(eltype(x))
_crosses(x::Union{Tuple, NamedTuple}) = all(_crosses, x)
_crosses(s::Source)                   = _crosses(s.payload)

"One evaluation of the source per cell, where the array lives; off the host, what a kernel cannot take by value is filled on the host and copied across."
function _cell_fill!(f::Field, env, grids::NamedTuple)
    if f.data isa Array || (_crosses(f.source) && _crosses(env) && _crosses(grids))
        _broadcast_fill!(f.data, _cell_of(f, adapt(f.to, env), grids), grids)
    else
        host   = Array{eltype(f)}(undef, size(f.data))
        hosted = map(g -> convert(Array, g), grids)
        copyto!(f.data, _broadcast_fill!(host, _cell_of(f, env, hosted), hosted))
        _warn_host_fill(f.data, f.source)
    end
    return f
end

"`(idx, combo)` over the product of the dep `grids`: the trailing array index and the `NamedTuple` of axis ⇒ value."
dep_combos(grids::NamedTuple{names}) where {names} =
    ((Tuple(ci), NamedTuple{names}(map(getindex, values(grids), Tuple(ci))))
     for ci in CartesianIndices(map(length, values(grids))))

function _block_fill!(f::MatrixField, env)
    for (idx, combo) in dep_combos(map(g -> convert(Array, vec(g)), f.grids))
        slice = view(f.data, :, :, idx...)
        block = adapt(f.to, evaluate(f.source, combo, env))
        size(block) == size(slice) || throw(DimensionMismatch("matrix field fill: the source's $(size(block)) block does " *
            "not fit the field's $(size(slice)) storage, which a source that regrids its operative axis " *
            "needs both layouts stated for — `Stage(spec, start_layout, end_layout)`, or, where the " *
            "stage sits inside a composite, the boundaries and interiors that put it between them."))
        copyto!(slice, block)
    end
    return f
end

_closure_site(fn) = (m = first(methods(fn)); string(m.file, ":", m.line))

"Once per buffer, name the closure whose field fills on the host and what would let it fill where it lies."
function _warn_host_fill(buffer, source)
    fn = _dep_closure(source)
    @warn "HouseholdStages: $(fn === nothing ? "a dep closure the stage builds" : "the dep closure at $(_closure_site(fn))") " *
        "fills a $(nameof(typeof(buffer))) buffer on the host and copies it across on every refill. " *
        "A source fills where the buffer lives when everything the kernel needs crosses into it by " *
        "value: its own captures must be isbits (`env` may carry arrays, a capture may not), the " *
        "arrays `env` holds must have isbits eltype, and its dep axes must have isbits levels." maxlog=1 _id=Symbol(objectid(buffer))
    return nothing
end
