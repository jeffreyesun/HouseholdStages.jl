# Transition kernels — the linear operator `K` a stage applies: `forward!(dest, k, src; scratch)` is
# `K · src`, `backward!` is `Kᵀ · src`, `kernel_scratch(k, start_layout, end_layout, T)` its plan and
# `operative_dim(k)` the axis it contracts.

using LinearAlgebra: UniformScaling, I, transpose

# Identity & the generic scratch fallback #
#-----------------------------------------#

forward!(dest, ::UniformScaling, src; scratch)  = copyto!(dest, src)
backward!(dest, ::UniformScaling, src; scratch) = copyto!(dest, src)

"The array dimension a kernel contracts, or `nothing` for a kernel that acts on no axis."
function operative_dim end
operative_dim(::UniformScaling) = nothing

kernel_scratch(::Any, ::GriddedLayout, ::GriddedLayout, ::Type) = (;)

"The matrix field a kernel owns, a tuple of them, or `nothing` for a kernel holding its data in its own slots."
kernel_field(::Any) = nothing

# Shared per-cell destination data #
#----------------------------------#

_dim(::Val{D}) where {D} = D

destinations(::Any) = nothing   # a kernel spreading a cell's mass lands it at no one position

struct DestinationField{D<:AbstractArray, A}
    destinations :: D
    axis         :: A    # Val(dim): the contracted axis position, with integer landings for a scatter and float positions for an interpolation
end
