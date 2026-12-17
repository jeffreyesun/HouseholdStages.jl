using Test, HouseholdStages

# The public accessor set is UNIFORM over every stage: whether a stage is a leaf or a composite is
# an implementation detail, and nothing a caller can reach distinguishes them. One battery — `start_layout`, `end_layout`, `layout`, `V_start_buffer`, `Λ_end_buffer`,
# `effective_env_slice`, `.spec`, `backward!`, `forward!` — therefore runs over a primitive, a
# `ChainStage` and a `ProductStage`, in a square and a regridding version of each, and asserts the
# same answers from all six. The `layout` property is exercised in both directions along the way: it
# returns for the square stages and throws for the regridding ones.
#
# Module-wrapped so the battery's names don't clash with sibling test files' globals — and so that
# `layout` here is the exported accessor rather than some earlier file's leftover binding.

module StageAccessorTests

using Test, HouseholdStages

L     = GriddedLayout(:group => Discrete([1]), :x => Discrete([1.0, 2.0, 3.0]))
L_x1  = resize_axis(L, :x, 1)
L2    = grow_axis(L, :group, 2)
L2_x1 = grow_axis(L_x1, :group, 2)

# A square and a `3 → 1` collapsing MarkovStage, both reading their transition from `env` so the
# battery's env slice has content on every stage kind.
square_markov(key = :P)   = MarkovStage(L; axis=:x, transition_matrix=FromEnv(key))
collapse_markov(key = :Q) = MarkovStage(L, L_x1; axis=:x, transition_matrix=FromEnv(key))
accessor_env = (P = fill(1 / 3, 3, 3), Q = ones(1, 3))

"""
The full public accessor battery on one stage: the two layouts, the asserting `layout` property, the
two endpoint buffers, the env slice, the spec, and a `backward!`/`forward!` round trip that must land
in those same endpoint buffers.
"""
function accessor_battery(stage; start_l, end_l, env_slice)
    @test start_layout(stage) == start_l
    @test end_layout(stage)   == end_l

    # A2.3 — the singular property, legal only for a square stage.
    if start_l == end_l
        @test layout(stage) == start_l
    else
        @test_throws ArgumentError layout(stage)
    end

    # A4.7 — the layouts describe the buffers.
    @test size(V_start_buffer(stage)) == layout_size(start_l)
    @test size(Λ_end_buffer(stage))   == layout_size(end_l)

    @test effective_env_slice(stage) == env_slice
    @test effective_env_slice(stage) == effective_env_slice(stage.spec)
    @test stage.spec isa AbstractStageSpec

    V_start = backward!(stage, zeros(layout_size(end_l)), accessor_env)
    @test size(V_start) == layout_size(start_l)
    @test V_start === V_start_buffer(stage)          # the sweep writes into the endpoint buffer

    Λ_end = forward!(stage, ones(layout_size(start_l)))
    @test size(Λ_end) == layout_size(end_l)
    @test Λ_end === Λ_end_buffer(stage)
end

@testset "Accessor uniformity — square primitive / chain / product" begin
    accessor_battery(square_markov(); start_l=L, end_l=L, env_slice=(:P,))
    accessor_battery(IdentityStage(L) ∘ square_markov(); start_l=L, end_l=L, env_slice=(:P,))
    accessor_battery(square_markov() ⊕ square_markov(); start_l=L2, end_l=L2, env_slice=(:P,))
end

@testset "Accessor uniformity — regridding primitive / chain / product" begin
    accessor_battery(collapse_markov(); start_l=L, end_l=L_x1, env_slice=(:Q,))
    accessor_battery(IdentityStage(L) ∘ collapse_markov(); start_l=L, end_l=L_x1, env_slice=(:Q,))
    accessor_battery(collapse_markov() ⊕ collapse_markov(); start_l=L2, end_l=L2_x1, env_slice=(:Q,))
end

@testset "Accessor uniformity — a composite's env slice is the union over its components" begin
    @test Set(effective_env_slice(square_markov(:P) ∘ square_markov(:P2))) == Set((:P, :P2))
    @test Set(effective_env_slice(square_markov(:P) ⊕ square_markov(:P2))) == Set((:P, :P2))
    @test Set(effective_env_slice(square_markov(:P) ∘ square_markov(:P2))) == Set((:P, :P2))
end

# A4.7 over the whole primitive set. `W` carries a continuous axis for the interpolating and
# continuous-choice stages. Each stage appears in every direction its own restriction admits: Markov
# both ways, argmax and logit growing the choice axis, and the square-coded ones (Bucket B item B5)
# square.
W = GriddedLayout(:group => Discrete([1]), :w => GriddedContinuous([0.0, 1.0, 2.0, 3.0, 4.0]))
_mix_K(p) = [1 - p p / 2 p / 2; p / 2 1 - p p / 2; p / 2 p / 2 1 - p]

"The `@definestage` stage type names, read off the trait the macro emits — one method each."
definestage_names() =
    Set(nameof(m.sig.parameters[2].var.ub) for m in methods(HouseholdStages.spec_type) if m.module === HouseholdStages)

@testset "A4.7 — layouts match buffers, over every `@definestage` primitive" begin
    primitives = (IdentityStage(L),
                  UtilityStage(L; utility=1.0),
                  PointwiseScaleStage(L; backward=0.9, forward=1.0),
                  TimeDiscountingStage(L; β=0.95),
                  EntryStage(L; entry=zeros(layout_size(L))),
                  MarkovStage(L; axis=:x, transition_matrix=fill(1 / 3, 3, 3)),
                  MarkovStage(L, L_x1; axis=:x, transition_matrix=ones(1, 3)),
                  MarkovStage(L_x1, L; axis=:x, transition_matrix=fill(1 / 3, 3, 1)),
                  ArgmaxStage(L; axis=:x, reward=zeros(3, 3)),
                  ArgmaxStage(L_x1, L; axis=:x, reward=zeros(3, 1)),
                  LogitChoiceStage(L; axis=:x, cost_matrix=zeros(3, 3), ε=0.5),
                  LogitChoiceStage(L_x1, L; axis=:x, cost_matrix=zeros(3, 1), ε=0.5),
                  MixingStage(L; axis=:x, K_A=_mix_K(0.2), K_B=_mix_K(0.8), cost_scale=inv(2.0)),
                  DeterministicContinuousStage(W; axis=:w, destination=(; w) -> 0.5w + 1),
                  ContinuousArgmaxStage(W; axis=:w, reward=(; before, after) -> -0.5 * (after - 0.5before)^2),
                  MeanPreservingSpreadStage(W; axis=:w, θ_max=1.0, cost=(θ; env) -> θ^2),
                  GaussianLoadingStage(W; axis=:w, anchor=1.02, increment_mean=0.03,
                                       increment_sd=0.2, cost=(θ; env) -> 0.01θ^2))
    composites = (ForgetfulSumStage(L; axis=:x),
                  IdentityStage(L) ∘ ForgetfulSumStage(L; axis=:x),
                  ForgetfulSumStage(L; axis=:x) ⊕ ForgetfulSumStage(L; axis=:x))
    for s in (primitives..., composites...)
        @test size(V_start_buffer(s)) == layout_size(start_layout(s))
        @test size(Λ_end_buffer(s))   == layout_size(end_layout(s))
    end

    # The battery is the whole primitive set, not a sample of it: a fourteenth `@definestage` fails
    # here until it is added above.
    @test all(s -> components(s) === (), primitives)
    @test Set(nameof(typeof(s).name.wrapper) for s in primitives) == definestage_names()
end

# IdentityStage is the one stage whose two sweeps are pure pass-throughs, which states the buffer
# rule at its sharpest: the values arrive unchanged, in the stage's own endpoint buffers rather than
# aliased to the arrays the caller handed in.
@testset "IdentityStage — both sweeps pass their values through into the stage's own buffers" begin
    id = IdentityStage(GriddedLayout(:w => GriddedContinuous([0.0, 1.0, 2.0]),
                                     :z => Discrete([0.5, 1.5])))

    V_end   = randn(3, 2)
    V_start = backward!(id, V_end, nothing)
    @test V_start == V_end
    @test V_start !== V_end                  # written into the stage's buffer, not aliased
    @test V_start === V_start_buffer(id)

    Λ_start = rand(3, 2); Λ_start ./= sum(Λ_start)
    Λ_end   = forward!(id, Λ_start)
    @test Λ_end == Λ_start
    @test Λ_end !== Λ_start
    @test Λ_end === Λ_end_buffer(id)
end

# The exported stage surface #
#----------------------------#
# What a caller of the package may name, and what it may not (D7).

const EXPORTED_OVER_EVERY_STAGE = (:start_layout, :end_layout, :layout, :components, :interiors,
                                   :V_start_buffer, :Λ_end_buffer, :backward!, :forward!,
                                   :backward_adjoint!, :forward_adjoint!, :moments, :moment_names,
                                   :compute_moments!,
                                   :with_moments, :effective_env_slice, :tangent_grade, :persisted,
                                   :with_eltype, :with_precision, :to_device, :to_host, :bundle)

# The leaf-authoring protocol: names a stage author implements, never part of the public surface.
const NOT_EXPORTED = (:allocate, :allocate_kernel, :allocate_scratch, :allocate_cache,
                      :allocate_buffer, :io_scratch, :spec_type, :boundaries, :substages)

@testset "the exported stage surface is the set of operations total over every stage" begin
    exported = Set(names(HouseholdStages))
    @test all(in(exported), EXPORTED_OVER_EVERY_STAGE)
    @test !any(in(exported), NOT_EXPORTED)

    # The tree is walked through `components` alone.
    @test !isdefined(HouseholdStages, :substages)
    # What a leaf persists for an integrand is declared per leaf and read through one accessor, so
    # no readout layer and no in-sweep menu hook names anything in the module.
    @test !isdefined(HouseholdStages, :has_policy)
    for name in (:readout, :readout_names, :readout_leaf, :readout_component, :ReadoutField,
                 :declared_readouts, :_seat_menu!, :_pair_menu!)
        @test !isdefined(HouseholdStages, name)
    end
    @test persisted(square_markov()) === (;)

    # Every exported accessor above answers a leaf, a chain and a product alike.
    leaf, chain = square_markov(), IdentityStage(L) ∘ square_markov()
    prod        = square_markov() ⊕ square_markov()
    for stage in (leaf, chain, prod)
        @test components(stage) isa Tuple
        @test interiors(stage) isa Tuple
        @test length(interiors(stage)) == length(components(stage))
        @test start_layout(stage) isa AbstractLayout && end_layout(stage) isa AbstractLayout
        @test size(V_start_buffer(stage)) == layout_size(start_layout(stage))
        @test size(Λ_end_buffer(stage))   == layout_size(end_layout(stage))
        @test moment_names(stage) === () && moments(stage) === (;)
    end
    @test interiors(leaf) === ()          # total at a leaf, which has no components to describe
end

# One stage supertype #
#---------------------#

@testset "the stage hierarchy is `AbstractStage` and the concrete types directly under it" begin
    @test !isdefined(HouseholdStages, :AbstractPrimitiveStage)
    @test !isdefined(HouseholdStages, :AbstractCompositeStage)
    for stage in (square_markov(), IdentityStage(L) ∘ square_markov(), square_markov() ⊕ square_markov())
        @test stage isa AbstractStage
        @test supertype(typeof(stage)) === AbstractStage      # nothing sits in between
    end
end

@testset "what a stage persists, and the names it refuses" begin
    leaf = square_markov()
    @test persisted(leaf) === (;)
    @test persisted(IdentityStage(L) ∘ leaf) === (;)

    argmax = ArgmaxStage(GriddedLayout(:k => Discrete([1, 2])); axis = :k, reward = zeros(2, 2))
    backward!(argmax, zeros(2), NamedTuple())                   # seat the choice `persisted` reads
    @test keys(persisted(argmax)) === (:destinations,)
    @test persisted(argmax).destinations == HouseholdStages.destinations(argmax.kernel)
    @test !haskey(persisted(argmax), :θstar)
end

end # module
