# EntryKernel — the affine source #
#=================================#
# `forward! = · + g` adds the entering mass, the `ScalarField` the stage refills; `backward!` is the
# identity on V. Affine rather than linear, so the verbs are not a `K`/`Kᵀ` pair and `EntryStage`
# overrides the adjoints (stages/primitive/entry.jl).

struct EntryKernel{G}
    g :: G
end

forward!(dest, k::EntryKernel, src; scratch)  = (g = k.g.data; @. dest = src + g; dest)
backward!(dest, ::EntryKernel, src; scratch)  = copyto!(dest, src)
operative_dim(::EntryKernel) = nothing
