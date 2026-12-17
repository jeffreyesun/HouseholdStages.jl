"""
Specification of `n` stages running in parallel, one per level of `axis` — the block-diagonal direct
sum `⊕ᵢ Kᵢ`. Every factor must carry `axis` at size 1 in both of its layouts and span the same two
layouts as the others; their specs may differ freely.
"""
struct ProductStageSpec{Specs<:Tuple} <: AbstractStageSpec
    components :: Specs
    axis       :: Symbol
end

function ProductStageSpec(components::Tuple; axis::Symbol=:group)
    !isempty(components) || throw(ArgumentError("ProductStageSpec: a product needs at least one component."))
    return ProductStageSpec{typeof(components)}(components, axis)
end

components(spec::ProductStageSpec) = spec.components
tangent_grade(spec::ProductStageSpec) = _worst_grade(map(tangent_grade, spec.components))

"""
The built form of a product: the per-factor sub-stages, the fused `V` and `Λ` tensors and their
adjoints, in each of which every factor owns one product-axis slice, the product's own two layouts,
and each factor's interior.
"""
struct ProductStageBuffer{Stages<:Tuple, Av<:AbstractArray, Al<:AbstractArray, L1, L2, I<:Tuple} <: AbstractStageBuffer
    components   :: Stages
    V_fused      :: Av
    Λ_fused      :: Al
    dΛ_fused     :: Av
    dV_fused     :: Al
    start_layout :: L1
    end_layout   :: L2
    interiors    :: I
end

start_layout(buffer::ProductStageBuffer) = buffer.start_layout
end_layout(buffer::ProductStageBuffer)   = buffer.end_layout

"Stages running in parallel, one per level of the product axis."
struct ProductStage{Spec<:ProductStageSpec, Buffer<:ProductStageBuffer} <: AbstractStage
    spec   :: Spec
    buffer :: Buffer
end

components(stage::ProductStage) = stage.buffer.components

start_layout(stage::ProductStage) = start_layout(stage.buffer)
end_layout(stage::ProductStage)   = end_layout(stage.buffer)
interiors(stage::ProductStage)    = stage.buffer.interiors

_component_interior(stage::ProductStage) = interiors(stage)

_bundle_between(spec::ProductStageSpec, l_start, l_end, interior::Tuple, ::Type{T}) where {T} =
    ProductStage(spec, l_start, l_end, interior, T)

"""
Join built stages into a `ProductStage` along `axis`, growing it from 1 to the number of factors.
Each factor must carry `axis` at size 1 and span the same two layouts as the first apart from that
axis's coordinate, which the join supplies: `levels[k]` is factor `k`'s, `1:n` by default.
"""
function product(stages::AbstractStage...; axis::Symbol=:group, levels=1:length(stages))
    !isempty(stages) || throw(ArgumentError("product: a product needs at least one factor."))
    return _join(stages, axis, levels, "product")
end

"The `ProductStage` over `factors` along `axis` at `levels`, built from their specs and interiors: `product` and `⊕` differ only in the operands they turn into factors."
function _join(factors::Tuple, axis::Symbol, levels, who::AbstractString)
    n = length(factors)
    length(levels) == n || throw(ArgumentError("$who: $n factors take $n levels of `$axis`; got $(length(levels))."))
    for (i, s) in enumerate(factors)
        _assert_axis_size(start_layout(s), end_layout(s), axis, 1, "$who: factor $i",
                          "the fixed-layout invariant: declare `$axis` in the factors' layouts")
    end
    l_start, l_end = _axis_free(start_layout(first(factors)), axis), _axis_free(end_layout(first(factors)), axis)
    for (i, s) in enumerate(factors)
        _axis_free(start_layout(s), axis) == l_start && _axis_free(end_layout(s), axis) == l_end || throw(ArgumentError("$who: factor $i does not sit in parallel between the same two boundaries as factor 1.$(_layout_mismatch_hint(start_layout(s), start_layout(first(factors))))"))
    end
    _assert_homogeneous(factors, who)
    spec = ProductStageSpec(map(s -> s.spec, factors); axis)
    # Built from spec, then put back on the device the factors came from.
    return _relocate_like(ProductStage(spec, grow_axis(l_start, axis, levels),
                                       grow_axis(l_end, axis, levels),
                                       map(_component_interior, factors), eltype(first(factors))),
                          first(factors))
end

"`layout` with the product axis at one level, so factors compare whatever level each declares."
_axis_free(layout::GriddedLayout, axis::Symbol) = grow_axis(layout, axis, 1:1)

function _assert_axis_size(l_start, l_end, axis::Symbol, n::Int,
                           who::AbstractString, why::AbstractString)
    for (side, l) in (("start", l_start), ("end", l_end))
        got = axis in axisnames(l) ? _axis_size(l, axis) : "absent"
        got == n || throw(ArgumentError("$who: the `$axis` axis is size $got in the $side layout, but must be $n — $why."))
    end
    return nothing
end

ProductStage(spec::ProductStageSpec, start_layout::GriddedLayout, end_layout::GriddedLayout,
             interiors::Tuple=_no_interiors(spec.components), ::Type{T}=eltype(start_layout)) where {T} =
    ProductStage(spec, allocate(spec, start_layout, end_layout, interiors, T))

bundle(spec::ProductStageSpec, start_layout::GriddedLayout, end_layout::GriddedLayout,
       ::Type{T}=eltype(start_layout)) where {T} =
    ProductStage(spec, start_layout, end_layout, _no_interiors(spec.components), T)

"""
Build a product between two end layouts around one `interior` per factor — the form a product over
factors that regrid inside needs, each factor's interior as that factor reports it.
"""
bundle(spec::ProductStageSpec, start_layout::GriddedLayout, end_layout::GriddedLayout,
       interiors::Tuple, ::Type{T}=eltype(start_layout)) where {T} =
    ProductStage(spec, start_layout, end_layout, interiors, T)

# Allocate — build the factors, then the fused tensors they slice #
#-----------------------------------------------------------------#

"Refuse a product whose factors declare one moment name two ways: the factors emitting a name declare one `by`, and a `by` naming the product axis is emitted by every factor."
function _assert_combinable_moments(factors::Tuple, axis::Symbol)
    per = map(_moment_bys, factors)
    for name in unique(map(first, _flatmap(identity, per)))
        bys      = _flatmap(e -> Tuple(b for (n, b) in e if n === name), per)
        emitting = count(e -> any(n === name for (n, _) in e), per)
        allequal(bys) || throw(ArgumentError("product: the factors emit `$name` with different `by`, or as a moment in one and an integrand in another, $bys."))
        !(axis in first(first(bys))) || emitting == length(factors) || throw(ArgumentError("product: `$name` keeps the product axis `$axis`, which only $emitting of $(length(factors)) factors emit."))
    end
    return nothing
end

"Each factor built with the product axis at its own level, then the fused `V`/`Λ` tensors."
function allocate(spec::ProductStageSpec, start_layout::GriddedLayout, end_layout::GriddedLayout,
                  interiors::Tuple, ::Type{T}) where {T}
    n = length(spec.components)
    length(interiors) == n || throw(ArgumentError("ProductStage: one interior per component ($n); got $(length(interiors))."))
    _assert_axis_size(start_layout, end_layout, spec.axis, n, "ProductStage",
                      "one level per component")
    levels = axis_grid(start_layout, spec.axis)
    levels == axis_grid(end_layout, spec.axis) || throw(ArgumentError("ProductStage: the product axis `$(spec.axis)` carries the levels $levels entering and $(axis_grid(end_layout, spec.axis)) leaving."))

    components = ntuple(n) do i
        l_start = grow_axis(start_layout, spec.axis, levels[i:i])
        l_end   = grow_axis(end_layout, spec.axis, levels[i:i])
        _bundle_between(spec.components[i], l_start, l_end,
                        _relevelled(interiors[i], l_start, spec.axis), T)
    end
    _assert_combinable_moments(components, spec.axis)
    V_fused = fill!(similar(V_start_buffer(first(components)), T, layout_size(start_layout)), zero(T))
    Λ_fused = fill!(similar(Λ_end_buffer(first(components)),   T, layout_size(end_layout)),   zero(T))
    return ProductStageBuffer(components, V_fused, Λ_fused, zero(V_fused), zero(Λ_fused),
                              start_layout, end_layout, map(_component_interior, components))
end

# Backward / forward — per-component on slices of the fused tensor #
#------------------------------------------------------------------#

"""
Call `f(i, factor)` on each factor in order, unrolled over the factors' tuple so that no factor is boxed.
"""
_foreach_factor(f, stage::ProductStage) =
    (factors = components(stage); ntuple(i -> (f(i, factors[i]); nothing), Val(length(factors))); nothing)

"""
`selectdim(A, pdim, i:i)` with every index a `UnitRange`, so the view's type does not depend on `pdim`.
"""
_factor_slice(A, pdim, i) = view(A, ntuple(k -> k == pdim ? (i:i) : (1:size(A, k)), Val(ndims(A)))...)

function backward!(stage::ProductStage, V_end, env; env_changed = nothing)
    buffer = stage.buffer
    pdim   = axis_position(start_layout(stage), stage.spec.axis)   # the same position at both ends
    _foreach_factor(stage) do i, factor
        V_slice = _factor_slice(V_end, pdim, i)
        _factor_slice(buffer.V_fused, pdim, i) .= backward!(factor, V_slice, env; env_changed)
    end
    return buffer.V_fused
end

function forward!(stage::ProductStage, Λ_start::AbstractArray)
    buffer = stage.buffer
    pdim   = axis_position(start_layout(stage), stage.spec.axis)
    _foreach_factor(stage) do i, factor
        Λ_slice = _factor_slice(Λ_start, pdim, i)
        _factor_slice(buffer.Λ_fused, pdim, i) .= forward!(factor, copy(Λ_slice))
    end
    return buffer.Λ_fused
end

function compute_moments!(stage::ProductStage, Λ_start, env = nothing; env_changed = nothing)
    pdim = axis_position(start_layout(stage), stage.spec.axis)
    _foreach_factor(stage) do i, factor
        compute_moments!(factor, _factor_slice(Λ_start, pdim, i), env; env_changed)
    end
    return Λ_end_buffer(stage)
end

# Endpoint accessors — fused tensors #
#------------------------------------#

V_start_buffer(stage::ProductStage) = stage.buffer.V_fused
Λ_end_buffer(stage::ProductStage)   = stage.buffer.Λ_fused

# Collection — the factors' moments combined by name at the read #
#----------------------------------------------------------------#

"The factors' moments by name: a name several factors emit reports their sum, one whose `by` keeps the product axis their values concatenated along it."
function _read_moments(stage::ProductStage)
    per   = map(_read_moments, components(stage))
    names = Tuple(unique(_flatmap(keys, per)))
    return NamedTuple{names}(map(n -> _combine_over_factors(n, per, stage.spec.axis), names))
end

function _combine_over_factors(name::Symbol, per::Tuple, axis::Symbol)
    reads = filter(r -> haskey(r, name), per)
    by    = first(reads)[name].by
    vs    = map(r -> r[name].value, reads)
    k     = findfirst(==(axis), by)
    return (; value = k === nothing ? sum(vs) : cat(vs...; dims = k), by)
end

# `⊕` operator #
#--------------#

"""
Direct sum along `axis`, `:group` by default. A product operand on that axis contributes its factors
rather than itself, so `(a ⊕ b) ⊕ c`, `a ⊕ (b ⊕ c)` and `product(a, b, c)` are one stage; a product
on any other axis is a factor in its own right, and a product of products on distinct axes still
builds. The levels are supplied here, `1:n` over the spliced factors by default.
"""
⊕(a::AbstractStageSpec, b::AbstractStageSpec; axis::Symbol=:group) =
    ProductStageSpec((_product_factors(a, axis)..., _product_factors(b, axis)...); axis)

function ⊕(a::AbstractStage, b::AbstractStage; axis::Symbol=:group, levels=nothing)
    factors = (_product_factors(a, axis)..., _product_factors(b, axis)...)
    return _join(factors, axis, @something(levels, 1:length(factors)), "⊕")
end

_product_factors(x::Union{ProductStage, ProductStageSpec}, axis::Symbol) =
    _product_axis(x) === axis ? components(x) : (x,)
_product_factors(x::Union{AbstractStage, AbstractStageSpec}, ::Symbol) = (x,)

_product_axis(spec::ProductStageSpec)   = spec.axis
_product_axis(stage::ProductStage)      = stage.spec.axis

"`n` independent copies of `stage` joined along `axis`, each with its own kernel, scratch and cache."
replicate_across(stage::AbstractStage, axis::Symbol, n::Int; levels=1:n) =
    product(ntuple(_ -> stage, n)...; axis, levels)
replicate_across(spec::AbstractStageSpec, axis::Symbol, n::Int) =
    ProductStageSpec(ntuple(_ -> spec, n); axis)
