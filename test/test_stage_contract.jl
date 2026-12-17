module StageContractTest

# The stage contract, checked on every stage in the shared registry
# (stage_cases.jl) plus a worked example, `ReflectStage`, defined here.

using Test
using LinearAlgebra
using HouseholdStages
using HouseholdStages: ScatterKernel, destinations, operative_sizes, axis_position, layout_size
import HouseholdStages: allocate_kernel, backward!, persisted, tangent_grade
using HouseholdStages: kernel_scratch, operative_dim, io_scratch, assert_regrid_invariant, drop_axis,
                       effective_env_slice, V_start_buffer, Λ_end_buffer

const HS = HouseholdStages

include("stage_cases.jl")

# --- The worked example -------------------------------------------------------------------------
"""
Reflect one named `axis`: cell `i` moves to cell `n + 1 − i`. A fixed permutation, so the kernel is
seated once at allocation and `backward!` only applies it.
"""
@kwdef struct ReflectStageSpec <: AbstractAxisStageSpec
    axis :: Symbol
end

@definestage ReflectStage ReflectStageSpec

tangent_grade(::ReflectStageSpec) = :exact       # no choice is made, so no policy tangent is missing


# Gridded implementation #
#------------------------#

# Kernel: a `ScatterKernel` whose per-cell landing is the mirrored index along `axis`. The axis may not
# change size across the stage; that restriction is the stage's own and is refused by name.
function allocate_kernel(spec::ReflectStageSpec, ::Type, start_layout::GriddedLayout,
                         end_layout::GriddedLayout)
    n_start, n_end = operative_sizes(start_layout, end_layout, spec.axis)
    n_start == n_end || error("ReflectStage: `$(spec.axis)` must keep its size; got $n_start → $n_end.")
    d    = axis_position(start_layout, spec.axis)
    idx  = reshape(n_start + 1 .- (1:n_start), ntuple(k -> k == d ? n_start : 1, HS.naxes(start_layout)))
    dest = zeros(Int, layout_size(start_layout)) .+ idx        # one landing per cell, varying along `axis` only
    return ScatterKernel(dest, Val(d))
end

persisted(stage::ReflectStage) = (; destinations = destinations(stage.kernel))

# Both sweeps are the generic defaults: `backward!` solves through `PullBackOp`, applying the seated
# kernel's transpose, and `forward!` applies the kernel.
# --- end of the worked example --------------------------------------------------------------------

function build_reflect()
    layout = GriddedLayout(:k => GriddedContinuous([0.0, 1.0, 2.0, 3.0]), :z => Discrete([0.5, 1.5]))
    stage  = ReflectStage(layout; axis = :k)
    (stage, reshape(collect(1.0:8.0), 4, 2), fill(0.125, 4, 2), NamedTuple())
end

const STAGE_CASES = vcat(CASES, [("ReflectStage (worked example)", build_reflect)])

"Every primitive stage inside `stage`, recursing through chains and products."
_leaves(s::AbstractStage) =
    isempty(components(s)) ? (s,) : Tuple(Iterators.flatten(map(_leaves, components(s))))

const GRADES = (:exact, :exact_ae, :wrong_object)

@testset "stage contract — class, traits, allocators, cores, and seating on every primitive" begin
    for (name, build) in STAGE_CASES
        stage, V_end, Λ_start, env = build()
        @test typeof(with_eltype(stage, eltype(stage))) == typeof(stage)   # a free stage rebuilds at its own concrete type
        backward!(stage, copy(V_end), env)
        forward!(stage, copy(Λ_start))
        for leaf in _leaves(stage)
            @testset "$name / $(nameof(typeof(leaf)))" begin
                spec, sl, el = leaf.spec, start_layout(leaf), end_layout(leaf)
                T = eltype(V_start_buffer(leaf))

                # §1/§2 class: exactly one of the two, and the axis trait follows the class.
                isaxis, ispw = spec isa AbstractAxisStageSpec, spec isa AbstractPointwiseStageSpec
                @test isaxis ⊻ ispw
                ax = operative_axis(spec)
                @test isaxis ? (ax isa Symbol && ax === spec.axis) : ax === nothing
                @test tangent_grade(spec) in GRADES
                ispw && @test tangent_grade(spec) === :exact

                # §1 regrid invariant, as the inner constructor asserts it.
                @test (assert_regrid_invariant(spec, sl, el); true)
                if ax === nothing
                    @test sl == el
                else
                    @test drop_axis(sl, ax) == drop_axis(el, ax)
                end
                @test (ax === nothing || sl == el) == (try layout(leaf); true catch; false end)

                # §1 allocators: the io buffers sit on the two layouts at `T`; the kernel plan is merged in.
                sc = leaf.scratch
                @test size(sc.V_start) == layout_size(sl) && eltype(sc.V_start) == T
                @test size(sc.Λ_end)   == layout_size(el) && eltype(sc.Λ_end)   == T
                @test sc.kernel_scratch isa NamedTuple
                @test keys(io_scratch(sl, el, T)) ⊆ keys(sc)

                # §1 the solve: a leaf runs its solve op through the stage and answers its own V_start buffer.
                Ve = randn(T, layout_size(el)...)
                op = solve_op(leaf, env)
                @test granularity(op) in (Val(:stratumwise), Val(:whole))
                @test first(inputs(op, leaf, Ve)) === sc.V_start      # the written payload comes first
                @test backward!(leaf, Ve, env) === sc.V_start
                Λs = rand(T, layout_size(sl)...)
                Λe = forward!(sc.Λ_end, spec, sl, el, Λs; kernel = leaf.kernel, scratch = sc)
                @test Λe === sc.Λ_end

                # §1 seating: the stage's forward is the seated kernel's forward verb, nothing more.
                Λk = similar(sc.Λ_end)
                forward!(Λk, leaf.kernel, Λs; scratch = sc.kernel_scratch)
                @test isapprox(Λk, sc.Λ_end; rtol = 1e-12, atol = 1e-14)

                # §1 the spec is layout-free: rebuilding from it at the same eltype reproduces the type.
                @test typeof(bundle(spec, sl, el, HS.menu(leaf), T)) == typeof(leaf)

                # §1 env: the slice is a tuple of field names.
                @test effective_env_slice(spec) isa Tuple && all(k -> k isa Symbol, effective_env_slice(spec))
            end
        end
    end
end

@testset "ReflectStage — the worked example reflects, conserves mass, and satisfies duality" begin
    stage, V_end, Λ_start, env = build_reflect()
    V_start = copy(backward!(stage, V_end, env))
    @test V_start == V_end[end:-1:1, :]
    @test axis_grid(end_layout(stage), :k)[Array(persisted(stage).destinations)][:, 1] == [3.0, 2.0, 1.0, 0.0]
    Λ_end = copy(forward!(stage, Λ_start))
    @test Λ_end == Λ_start[end:-1:1, :]
    @test sum(Λ_end) ≈ sum(Λ_start)
    @test sum(V_start .* Λ_start) ≈ sum(V_end .* Λ_end)                   # ⟨Kᵀ V, Λ⟩ = ⟨V, K Λ⟩
    @test tangent_grade(stage) === :exact
    @test HS.with_precision(stage, Float32) isa ReflectStage
    lay2 = GriddedLayout(:k => GriddedContinuous([0.0, 1.0, 2.0]), :z => Discrete([0.5, 1.5]))
    @test_throws ErrorException ReflectStage(start_layout(stage), lay2; axis = :k)   # its own restriction, by name
end

@testset "∘ — one built leaf fills one slot" begin
    L  = GriddedLayout(:z => Discrete([0.5, 1.5]))
    mk() = MarkovStage(L; axis = :z, transition_matrix = [0.8 0.2; 0.2 0.8])
    s  = mk()
    @test_throws "two slots" s ∘ s
    @test_throws "two slots" (s ∘ mk()) ∘ s
    @test backward!(mk() ∘ mk(), [1.0, 2.0], NamedTuple()) ≈ [1.32, 1.68] atol = 1e-12
end

end # module
