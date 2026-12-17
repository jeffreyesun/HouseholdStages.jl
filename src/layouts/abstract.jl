# State-space layouts — the representations a stage's value function and distribution live on: the
# axis representations, the `AbstractLayout` supertype, and the representation-free allocation defaults.

# Axis representations #
#----------------------#
# An axis representation carries only its grid or levels; the axis name lives in the layout.

"An axis representation: the grid or levels one state axis is discretised on; the layout holding it names it."
abstract type AxisRep end

"A continuous (interpolated) state axis, backed by a numeric grid."
struct GriddedContinuous{T<:Real, V<:AbstractVector{T}} <: AxisRep
    grid :: V
end

"A discrete state axis: a finite vector of levels (`Float64`, `Int`, `Symbol`, …)."
struct Discrete{T, V<:AbstractVector{T}} <: AxisRep
    levels :: V
end

"""
A continuous-grid axis: `n` points on `[lo, hi]` with `:linear` or `:log` spacing. `:log` hits both
endpoints exactly and concentrates points near `lo`, the more so the smaller `shift`.
"""
function GriddedContinuous(lo::Real, hi::Real, n::Int;
                           spacing::Symbol = :linear, shift::Real = 1.0)
    E = float(promote_type(typeof(lo), typeof(hi)))    # grid eltype follows the endpoints, not a literal
    loE, hiE, s = convert(E, lo), convert(E, hi), convert(E, shift)
    if spacing === :linear
        return GriddedContinuous(collect(range(loE, hiE; length = n)))
    elseif spacing === :log
        grid = [exp(t) * s - s + loE
                for t in range(zero(E), log((hiE - loE + s) / s); length = n)]
        return GriddedContinuous(grid)
    else
        error("GriddedContinuous: spacing must be :linear or :log, got :$spacing")
    end
end

"The number of grid points or levels of an axis representation."
axissize(r::GriddedContinuous) = length(r.grid)
axissize(r::Discrete)          = length(r.levels)

"The grid points or levels of an axis representation."
axisvalues(r::GriddedContinuous) = r.grid
axisvalues(r::Discrete)          = r.levels

# Equality is structural: two representations built independently from the same grid compare equal.
Base.:(==)(a::GriddedContinuous, b::GriddedContinuous) = a.grid == b.grid
Base.:(==)(a::Discrete, b::Discrete)                   = a.levels == b.levels
Base.hash(r::GriddedContinuous, h::UInt) = hash(r.grid,   hash(:GriddedContinuous, h))
Base.hash(r::Discrete, h::UInt)          = hash(r.levels, hash(:Discrete, h))

"The representation at precision `F`; integer and symbol levels pass through."
_retype_axis(r::GriddedContinuous, ::Type{F}) where {F} = GriddedContinuous(collect(F, r.grid))
_retype_axis(r::Discrete{<:AbstractFloat}, ::Type{F}) where {F} =
    (l = collect(F, r.levels); allunique(l) || error("Discrete levels $(r.levels) collide at $F."); Discrete(l))
_retype_axis(r::AxisRep, ::Type) = r

# Layout supertype + representation stubs #
#-----------------------------------------#

"A representation of the state space: how the value function's axes are discretised."
abstract type AbstractLayout end

Base.eltype(::Type{L}) where {L<:AbstractLayout} = error("eltype($L): this layout type declares no precision.")

"Persistent build storage for a stage between its two boundary layouts; `nothing` unless the stage declares some."
allocate_cache(spec, ::Type, ::AbstractLayout, ::AbstractLayout) = nothing
