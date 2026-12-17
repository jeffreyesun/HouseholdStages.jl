module KernelContractTest

using Test
using HouseholdStages
using LinearAlgebra
using HouseholdStages: kernel_scratch, operative_dim, forward!, backward!, axis_position,
                        V_start_buffer, Λ_end_buffer, layout_size

# The kernel contract (STAGES_ARCHITECTURE §3), checked on every kernel the stages in `CASES`
# (stage_cases.jl) build: the two verbs, the plan, the contracted axis, and the transpose pairing.

const HS = HouseholdStages

include("stage_cases.jl")

"Every primitive stage inside `stage`, recursing through chains and products."
_leaves(s::AbstractStage) =
    isempty(components(s)) ? (s,) : Tuple(Iterators.flatten(map(_leaves, components(s))))

"Whether a seated kernel's two verbs are an exact transpose pair."
_transpose_pair(k)                  = true
_transpose_pair(k::HS.EntryKernel)  = false                      # affine: `· + g`
_transpose_pair(k::HS.PointwiseScale) = HS._scale(k) == HS._forward_scale(k)

const KERNEL_TYPES = (LinearAlgebra.UniformScaling, HS.PointwiseScale, HS.DenseKernel, HS.LogitChoiceKernel,
                      HS.ScatterKernel, HS.InterpKernel, HS.GaussianRowKernel,
                      HS.MixingKernel, HS.EntryKernel)

_kind(k) = typeof(k).name.wrapper

@testset "kernel contract — verbs, plan, axis, and pairing on every seated kernel" begin
    seen = Set{Any}()
    for (name, build) in CASES
        stage, V_end, Λ_start, env = build()
        backward!(stage, copy(V_end), env)                        # seat every kernel in the tree
        forward!(stage, copy(Λ_start))
        for leaf in _leaves(stage)
            @testset "$name / $(nameof(typeof(leaf)))" begin
                k, sl, el = leaf.kernel, start_layout(leaf), end_layout(leaf)
                T  = eltype(V_start_buffer(leaf))
                push!(seen, _kind(k))

                # The plan: a NamedTuple, merged in by @definestage under `kernel_scratch`.
                ks = leaf.scratch.kernel_scratch
                @test ks isa NamedTuple
                @test kernel_scratch(k, sl, el, T) isa NamedTuple

                # The axis: `nothing` exactly for the pointwise class, else the spec's axis position.
                ax, od = operative_axis(leaf.spec), operative_dim(k)
                if ax === nothing
                    @test od === nothing
                else
                    @test od == axis_position(sl, ax)
                end

                # The verbs: each runs against the plan alone, and returns its destination.
                V = randn(T, layout_size(el)); Λ = rand(T, layout_size(sl))
                Vs = similar(V, layout_size(sl)); Λe = similar(Λ, layout_size(el))
                @test backward!(Vs, k, V; scratch = ks) === Vs
                @test forward!(Λe, k, Λ; scratch = ks) === Λe

                # The pairing: ⟨Kᵀ V, Λ⟩ = ⟨V, K Λ⟩ for every kernel that is a transpose pair.
                if _transpose_pair(k)
                    @test isapprox(sum(Vs .* Λ), sum(V .* Λe); rtol = 1e-10, atol = 1e-12)
                end
            end
        end
    end
    # Every kernel type the package defines is exercised by the registry.
    for K in KERNEL_TYPES
        @test K in seen
    end
end

end # module
