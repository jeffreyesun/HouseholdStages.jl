# GriddedLayout — the dense histogram-on-a-grid representation: its axis geometry and its allocators.

"""
An ordered tuple of axis representations, with the axis `Names` and the model's precision `T` in the
type parameters. Construct via `GriddedLayout([T,] :name => rep, ...)`, `T` defaulting to `Float64`.
"""
struct GriddedLayout{Names, Axes<:Tuple, T} <: AbstractLayout
    axes :: Axes
end

Base.eltype(::Type{<:GriddedLayout{Names, Axes, T}}) where {Names, Axes, T} = T

_layout(names, axes::Tuple, ::Type{T}) where {T} = GriddedLayout{names, typeof(axes), T}(axes)

function GriddedLayout(::Type{F}, pairs::Pair{Symbol, <:AxisRep}...) where {F<:AbstractFloat}
    names = map(first, pairs)
    if length(unique(names)) != length(names)
        error("GriddedLayout axis names must be unique; got $(names)")
    end
    return _layout(names, map(p -> _retype_axis(last(p), F), pairs), F)
end
GriddedLayout(pairs::Pair{Symbol, <:AxisRep}...) = GriddedLayout(Float64, pairs...)

with_eltype(l::GriddedLayout, ::Type{F}) where {F<:AbstractFloat} =
    _layout(axisnames(l), map(r -> _retype_axis(r, F), l.axes), F)

# Geometry #
#----------#

"The axis names of a layout, in dimension order."
axisnames(::GriddedLayout{Names}) where {Names} = Names
axisnames(::Type{<:GriddedLayout{Names}}) where {Names} = Names

naxes(layout::GriddedLayout) = length(layout.axes)

"The array size of a layout, one entry per axis."
layout_size(layout::GriddedLayout) = map(axissize, layout.axes)

"The position of axis `name` among `layout`'s axes, which is its array dimension; an unknown name is refused."
function axis_position(layout::GriddedLayout, name::Symbol)
    names = axisnames(layout)
    idx = findfirst(==(name), names)
    idx === nothing && error("axis :$name not found in layout with names $(names)")
    return idx
end

"The grid or levels of axis `name` on `layout`."
axis_grid(layout::GriddedLayout, name::Symbol) =
    axisvalues(layout.axes[axis_position(layout, name)])

# Precision is part of a layout's identity.
Base.:(==)(a::GriddedLayout, b::GriddedLayout) = axisnames(a) == axisnames(b) && eltype(a) === eltype(b) && a.axes == b.axes
Base.hash(l::GriddedLayout, h::UInt) = hash(l.axes, hash(eltype(l), hash(axisnames(l), hash(:GriddedLayout, h))))

_layout_mismatch_hint(a, b) = (a isa GriddedLayout && b isa GriddedLayout && axisnames(a) == axisnames(b) && a.axes == b.axes) ?
    " (they differ only in precision: $(eltype(a)) vs $(eltype(b)))" : ""

_axis_size(layout::GriddedLayout, a::Symbol) = axissize(layout.axes[axis_position(layout, a)])

operative_sizes(start_layout::GriddedLayout, end_layout::GriddedLayout, axis::Symbol) =
    (_axis_size(start_layout, axis), _axis_size(end_layout, axis))

"`layout` without axis `name`."
function drop_axis(layout::GriddedLayout, name::Symbol)
    pos   = axis_position(layout, name)
    names = axisnames(layout)
    new_names = (names[1:pos-1]..., names[pos+1:end]...)
    new_axes  = (layout.axes[1:pos-1]..., layout.axes[pos+1:end]...)
    return _layout(new_names, new_axes, eltype(layout))
end

"`layout` with `name` shrunk to its first `n` coordinates."
function resize_axis(layout::GriddedLayout, name::Symbol, n::Int)
    pos = axis_position(layout, name)
    axissize(layout.axes[pos]) == n && return layout                       # already the requested size
    axes = ntuple(i -> i == pos ? _resize_axis(layout.axes[i], n) : layout.axes[i],
                  length(layout.axes))
    return _layout(axisnames(layout), axes, eltype(layout))
end

"`layout` with `name` replaced by the discrete coordinates `levels`, or the integer levels `1:n`."
function grow_axis(layout::GriddedLayout, name::Symbol, levels::AbstractVector)
    pos  = axis_position(layout, name)
    axes = ntuple(i -> i == pos ? Discrete(collect(levels)) : layout.axes[i],
                  length(layout.axes))
    return _layout(axisnames(layout), axes, eltype(layout))
end

grow_axis(layout::GriddedLayout, name::Symbol, n::Int) = grow_axis(layout, name, 1:n)

_resize_axis(r::GriddedContinuous, n::Int) = GriddedContinuous(r.grid[1:n])
_resize_axis(r::Discrete, n::Int)          = Discrete(r.levels[1:n])

# Cells iteration #
#-----------------#

function _cell_pair(values::V, ci::CartesianIndex{N}, ::Val{Names}) where {Names, V, N}
    idx_nt  = NamedTuple{Names}(Tuple(ci))
    cell_nt = NamedTuple{Names}(ntuple(i -> values[i][ci[i]], Val(N)))
    return (idx_nt, cell_nt)
end

"Iterate the layout's cells in column-major order, yielding `(idx, cell)`."
function cells(layout::GriddedLayout{Names}) where {Names}
    values = map(axisvalues, layout.axes)
    sizes  = layout_size(layout)
    return (_cell_pair(values, ci, Val(Names)) for ci in CartesianIndices(sizes))
end

"The cells' values as a layout-shaped `Array{NamedTuple}`, for per-cell broadcasts."
function cell_array(layout::GriddedLayout{Names}) where {Names}
    values = map(axisvalues, layout.axes)
    return [NamedTuple{Names}(map(getindex, values, Tuple(cart)))
            for cart in CartesianIndices(layout_size(layout))]
end

# Allocation — the stage allocators' defaults on this representation #
#--------------------------------------------------------------------#

allocate_buffer(layout::GriddedLayout, ::Type{T}) where {T} = zeros(T, layout_size(layout))

"""
The buffers a leaf writes into: `V_start` and the adjoint `dΛ_start` on its start layout, `Λ_end` and
the adjoint `dV_end` on its end layout.
"""
io_scratch(start_layout::GriddedLayout, end_layout::GriddedLayout, ::Type{T}) where {T} =
    (V_start  = allocate_buffer(start_layout, T),
     Λ_end    = allocate_buffer(end_layout, T),
     dΛ_start = allocate_buffer(start_layout, T),
     dV_end   = allocate_buffer(end_layout, T))

"Kernel storage for a stage between these layouts; `nothing` unless the stage carries a transition."
allocate_kernel(spec, ::Type, ::GriddedLayout, ::GriddedLayout) = nothing

"Compute scratch for a stage between these layouts: the I/O buffers, plus whatever else the stage declares."
allocate_scratch(spec, ::Type{T}, start_layout::GriddedLayout, end_layout::GriddedLayout) where {T} =
    io_scratch(start_layout, end_layout, T)
