# Relocation coverage for `to_device`/`to_host` (src/lifts/gpu.jl), run on the CPU with a *copying*
# adaptor so the whole battery is exercised without a device. The copy makes relocation observable
# by object identity: a type with no rebuild rule would hand the relocated stage the host's own
# array, and the completeness check below catches exactly that. The same copy is what makes the
# write-through check meaningful — a relocated stage must own its buffers, so running it leaves the
# host stage's arrays untouched.

module DeviceMoveTest

using Test
using HouseholdStages
using Adapt
using ForwardDiff

const HS = HouseholdStages

include("device_walk.jl")
include("stage_cases.jl")

# A relocation that copies rather than crossing a device boundary.
struct CopyTo end
Adapt.adapt_storage(::CopyTo, x::AbstractArray) = copy(x)

# A second residency: an array wrapper with its own relocation rule, so the homogeneity check and the
# device-aware constructors have two devices to tell apart without a GPU. It is only ever wrapped and
# unwrapped here — nothing built on it is swept.
struct FakeArray{T, N, A<:AbstractArray{T, N}} <: AbstractArray{T, N}
    data :: A
end
Base.size(x::FakeArray)               = size(x.data)
Base.getindex(x::FakeArray, i...)     = getindex(x.data, i...)
Base.setindex!(x::FakeArray, v, i...) = setindex!(x.data, v, i...)
Base.similar(x::FakeArray, ::Type{T}, dims::Dims) where {T} = FakeArray(similar(x.data, T, dims))
Adapt.adapt_storage(::Type{FakeArray}, x::AbstractArray) = FakeArray(x)
Adapt.adapt_storage(::Type{FakeArray}, x::FakeArray)     = x

# --- checks ---------------------------------------------------------------

@testset "to_device — relocation is complete, contained, and side-effect free" begin
    for (name, build) in CASES
        @testset "$name" begin
            stage, V_end, Λ_start, env = build()
            backward!(stage, copy(V_end), env)                  # seat the lazily-filled slots
            forward!(stage, copy(Λ_start))
            V_ref = copy(backward!(stage, copy(V_end), env))
            Λ_ref = copy(forward!(stage, copy(Λ_start)))

            host     = reachable_arrays(stage)
            host_ids = Base.IdSet{Any}(host)
            moved    = to_device(stage, CopyTo())

            # Completeness: no array object survives the relocation by reference.
            @test !any(a -> a in host_ids, reachable_arrays(moved))

            # Containment: the spec and the two layouts are carried, not rebuilt — and each lands in
            # its own slot, which only a stage whose ends differ can tell (see the testset below).
            @test moved.spec === stage.spec
            @test start_layout(moved) === start_layout(stage)
            @test end_layout(moved)   === end_layout(stage)

            # The relocated stage owns its buffers: running it leaves the host stage alone and
            # reproduces the host result exactly.
            snapshot = map(copy, host)
            V_moved  = copy(backward!(moved, copy(V_end), env))
            Λ_moved  = copy(forward!(moved, copy(Λ_start)))
            @test all(isequal(a, b) for (a, b) in zip(host, snapshot))
            @test isequal(V_moved, V_ref)
            @test isequal(Λ_moved, Λ_ref)

            # Round trip: the `Array` adaptor is the inverse spelling.
            home = to_host(moved)
            @test isequal(copy(backward!(home, copy(V_end), env)), V_ref)
            @test isequal(copy(forward!(home, copy(Λ_start))), Λ_ref)
        end
    end
end

@testset "to_device — the two layouts land in their own slots" begin
    # `lifts/gpu.jl` rebuilds a primitive positionally, so the start and end layouts are two
    # arguments in a fixed order. On a stage built through the one-layout sugar they are one object,
    # and every check above it passes whichever order the rebuild uses. A stage that regrids is what
    # gives the order content: swap the two slots and its relocated copy reports its ends the wrong
    # way round, and A4.7 — layouts matching the buffers they describe — fails on the relocated stage.
    stage, = build_markov_marginalize()
    moved  = to_device(stage, CopyTo())
    @test layout_size(start_layout(stage)) != layout_size(end_layout(stage))
    @test start_layout(moved) == start_layout(stage)
    @test end_layout(moved)   == end_layout(stage)
    @test size(V_start_buffer(moved)) == layout_size(start_layout(moved))
    @test size(Λ_end_buffer(moved))   == layout_size(end_layout(moved))
end

@testset "to_device — closure captures and mutable slots" begin
    # A pairwise reward that crosses into a kernel keeps its reserved `before`/`after` names and is
    # carried unchanged; its plan grids relocate, so the device refill evaluates cellwise. An
    # env-reading reward is what keeps refilling at all.
    cgrid = collect(range(0.0, 10.0; length = 21))
    stage = ContinuousArgmaxStage(GriddedLayout(:a => GriddedContinuous(cgrid));
        reward = (; before, after, env) -> -0.5 * (after - (0.5 * before + env.t))^2, axis = :a)
    backward!(stage, [-0.05 * (g - 5.0)^2 for g in cgrid], (t = 1.0,))
    moved = to_device(stage, CopyTo())
    @test moved.scratch.U.source === stage.scratch.U.source
    @test moved.scratch.bestk !== stage.scratch.bestk          # walk buffer relocates like any array

    # The two-sided scale's kernel holds its two fields; they relocate with it and resolve independently after.
    pl   = PointwiseScaleStage(GriddedLayout(:z => Discrete([0.5, 1.5])); backward = FromEnv(:β), forward = 1)
    backward!(pl, [1.0, 2.0], (β = 0.96,))
    mpl  = to_device(pl, CopyTo())
    @test HouseholdStages._scale(mpl.kernel) == 0.96                   # the seated kernel relocates
    @test mpl.kernel.a.data == 0.96                                    # and so does the field's value
    backward!(mpl, [1.0, 2.0], (β = 0.5,))
    @test HouseholdStages._scale(mpl.kernel) == 0.5                    # resolving on the moved stage…
    @test HouseholdStages._scale(pl.kernel) == 0.96                    # …leaves the host twin's as it was

    # `EntryKernel` is a mutable `Any` slot — the relocated stage owns its own.
    es, Ve, Λe, ee = build_entry()
    backward!(es, copy(Ve), ee)
    mes = to_device(es, CopyTo())
    @test mes.kernel !== es.kernel
end

@testset "to_device — an env-resolved field refills where the stage lives" begin
    # Relocation BEFORE the first `backward!`, the ordering `build → to_device → solve` produces and
    # the ordering `to_device(lift_jacobian(stage), …)` produces unconditionally. Nothing has seated
    # the field yet, so the refill itself has to put the env-resolved payload on the far side of the
    # relocation: with a copying adaptor that shows up as a copy of the env array, not the array.
    wealth = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]))
    v      = [0.5, 1.5, 1.9]
    cases  = (
        ("UtilityStage",  UtilityStage(wealth; utility = FromEnv(:v)),                  (v = v,)),
        ("EntryStage",    EntryStage(wealth; entry = FromEnv(:v)),                      (v = v,)),
        ("DetContStage",  DeterministicContinuousStage(wealth;
                              destination = FromEnv(:v), axis = :wealth),               (v = v,)),
    )
    for (name, stage, env) in cases
        @testset "$name" begin
            moved  = to_device(stage, CopyTo())
            backward!(moved, zeros(3), env)
            fields = [f for f in HS.fields(moved) if f isa HS.ScalarField]
            @test !isempty(fields)
            @test all(f -> f.data !== env.v, fields)     # relocated, not aliased to the env array
            @test all(f -> f.data == env.v, fields)
        end
    end
end

@testset "to_device — a jacobian-lifted FromEnv field stays open for a Dual" begin
    # `lift_jacobian` hands back a freshly allocated stage, so this relocation is always the
    # unseated one. The field holds the `NaN` sentinel, not an array: narrowing its declared slot to
    # that sentinel's `Float64` would turn the `Dual` refill into a conversion error.
    layout = GriddedLayout(:x => Discrete([1, 2, 3]))
    stage  = lift_jacobian(UtilityStage(layout; utility = FromEnv(:c)); n_dual = 1)
    moved  = to_device(stage, CopyTo())
    D      = eltype(V_start_buffer(moved))
    c      = D(2.0, ForwardDiff.Partials((1.0,)))
    V      = backward!(moved, fill(zero(D), 3), (c = c,))
    @test all(v -> ForwardDiff.value(v) == 2.0 && ForwardDiff.partials(v)[1] == 1.0, V)
end

@testset "to_device — the isbits-eltype gate" begin
    payload = (syms = [:a, :b], nums = [1.0, 2.0])
    moved   = adapt(HS.MoveTo(CopyTo()), payload)
    @test moved.syms === payload.syms       # a non-isbits eltype stays host-resident
    @test moved.nums !== payload.nums
    @test moved.nums == payload.nums
end

@testset "to_device — a menu-bearing stage carries its menu and pairs where it lives" begin
    # The moments are on the stage and are carried; the fields and value arrays relocate, and
    # `moments` reads the paired values back as host values.
    P      = [0.5 0.5; 0.5 0.5]
    layout = GriddedLayout(
        :wealth => GriddedContinuous([1.0, 2.0, 3.0, 4.0]),
        :income => Discrete([0.5, 1.5]),
    )
    chain = moments_at_end(MarkovStage(layout; axis = :income, transition_matrix = P); avg_wealth = :wealth)
    Λ     = fill(1 / 8, 4, 2)
    backward!(chain, zeros(4, 2), NamedTuple())
    Λ_end = copy(forward!(chain, Λ))
    compute_moments!(chain, Λ, NamedTuple())

    moved = to_device(chain, CopyTo())
    @test moment_names(moved) === (:avg_wealth,)
    @test moved.moments[:avg_wealth].value !== chain.moments[:avg_wealth].value
    backward!(moved, zeros(4, 2), NamedTuple())
    Λ_moved = copy(forward!(moved, Λ))
    compute_moments!(moved, Λ, NamedTuple())
    @test moments(moved).avg_wealth ≈ 2.5 atol = 1e-12
    @test moments(moved).avg_wealth == moments(chain).avg_wealth
    @test isequal(Λ_moved, Λ_end)
end

@testset "composition is homogeneous in residency, and a rebuild lands where its operand lives" begin
    # R1: `∘` and `⊕` refuse operands on different devices, as they refuse operands of different
    # eltype — a composite that straddled two would build and die at its first sweep. R11: every
    # constructor builds from spec on the host, so a `product` over relocated operands and a lift of
    # a relocated stage are put back where the operand lives.
    L    = GriddedLayout(:group => Discrete([1]), :z => Discrete([0.5, 1.5]))
    mk() = MarkovStage(L; axis = :z, transition_matrix = [0.7 0.3; 0.3 0.7])
    moved() = to_device(mk(), FakeArray)
    @test HS._stage_device(mk()) === Array && HS._stage_device(moved()) === FakeArray

    @test_throws "must share one device" moved() ∘ mk()
    @test_throws "must share one device" mk() ∘ moved()
    @test_throws "must share one device" moved() ⊕ mk()

    # Two operands on one device give a product on it — fused buffers included.
    p = moved() ⊕ moved()
    @test HS._stage_device(p) === FakeArray
    @test p.buffer.V_fused isa FakeArray && p.buffer.Λ_fused isa FakeArray
    @test all(c -> HS._stage_device(c) === FakeArray, components(p))

    # A lift rebuilds from spec, and lands back on the operand's device. So do the other two
    # rebuilds from spec, `with_precision` and `with_moments`, on a leaf, a chain and a product —
    # each handing back a free stage, as a stage built from scratch is.
    for build in (moved, () -> moved() ∘ moved(), () -> moved() ⊕ moved())
        for lifted in (with_eltype(build(), Float64), with_precision(build(), Float32),
                       with_moments(build(); U = at_end(:z)))
            @test HS._stage_device(lifted) === FakeArray
            tail = IdentityStage(HS.IdentityStageSpec(), start_layout(lifted), start_layout(lifted),
                                 eltype(lifted))
            @test lifted ∘ to_device(tail, FakeArray) isa ChainStage   # free, so it composes
        end
    end
    @test HS._stage_device(with_eltype(mk(), Float64)) === Array
    @test HS._stage_device(with_precision(mk(), Float32)) === Array
    @test HS._stage_device(with_moments(mk(); U = at_end(:z))) === Array

    # A stage that keeps its residency through `with_moments` still composes with one beside it.
    @test HS._stage_device(moved() ∘ with_moments(moved(); U = at_end(:z))) === FakeArray
end

@testset "to_device — a mover function is rejected at the door" begin
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]))
    stage  = MarkovStage(layout; axis = :z, transition_matrix = [0.7 0.3; 0.3 0.7])
    @test_throws ErrorException to_device(stage, x -> x)
end

end # module DeviceMoveTest
