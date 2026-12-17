# MixingKernel — a chosen lottery over two dense transitions #
#============================================================#
# `K_θ = θ·K_A + (1−θ)·K_B` per cell, with `θstar` the share routed through `K_A`; both verbs are the
# θ-weighted sum of the two contained `DenseKernel` verbs, so `K`/`Kᵀ` are an exact pair.

"The two dense transitions and the per-cell weight `θstar`, the share routed through `kA`."
struct MixingKernel{KA, KB, P<:AbstractArray}
    kA    :: KA
    kB    :: KB
    θstar :: P
end

kernel_scratch(k::MixingKernel, start_layout::GriddedLayout, end_layout::GriddedLayout, ::Type{T}) where {T} =
    (A = kernel_scratch(k.kA, start_layout, end_layout, T),
     B = kernel_scratch(k.kB, start_layout, end_layout, T),
     mixA = allocate_buffer(start_layout, T),
     mixB = allocate_buffer(end_layout, T))

operative_dim(k::MixingKernel) = operative_dim(k.kA)

kernel_field(k::MixingKernel) = (kernel_field(k.kA), kernel_field(k.kB))

function forward!(Λ_end, k::MixingKernel, Λ_start; scratch)
    θ = k.θstar
    @. scratch.mixA = θ * Λ_start
    forward!(Λ_end, k.kA, scratch.mixA; scratch=scratch.A)
    @. scratch.mixA = (1 - θ) * Λ_start
    forward!(scratch.mixB, k.kB, scratch.mixA; scratch=scratch.B)
    @. Λ_end = Λ_end + scratch.mixB
    return Λ_end
end

function backward!(V_start, k::MixingKernel, V_end; scratch)
    θ = k.θstar
    backward!(scratch.mixA, k.kA, V_end; scratch=scratch.A)
    backward!(V_start, k.kB, V_end; scratch=scratch.B)
    @. V_start = θ * scratch.mixA + (1 - θ) * V_start
    return V_start
end
