using Test
using HouseholdStages
using ForwardDiff

const HSM = HouseholdStages

# Small fixtures: a two-axis Markov stage and the chain of two of them.
_moments_layout() = GriddedLayout(
    :wealth => GriddedContinuous([1.0, 2.0, 3.0, 4.0]),
    :income => Discrete([0.5, 1.5]),
)
_uniform_shock(layout = _moments_layout()) =
    MarkovStage(layout; axis = :income, transition_matrix = [0.5 0.5; 0.5 0.5])
_wealth_grid() = axis_grid(_moments_layout(), :wealth)


@testset "at_start / at_end — a moment spec, and the names its integrand declares" begin
    m = at_end(:wealth)
    @test m isa MomentSpec
    @test m.side === :end && m.by === () && m.fiber === nothing
    @test at_start(:wealth).side === :start
    @test at_end(:wealth; by = :income).by === (:income,)
    @test at_end(:wealth; by = (:income, :wealth)).by === (:income, :wealth)
    @test at_end(:wealth; fiber = :income).fiber === :income
    # `cell` is the one reserved keyword: it names no axis, and the rest of the signature does.
    @test HSM.declared_names(at_start((; wealth) -> wealth).integrand) === (:wealth,)
    @test HSM.declared_names(at_start((; wealth, cell) -> wealth - cell.θstar).integrand) === (:wealth, :cell)
    @test HSM.declared_deps(at_start((; wealth, cell) -> wealth - cell.θstar).integrand,
                            _moments_layout(); reserved = (:cell,)) === (:wealth,)
    @test HSM.declared_names(at_end(1.0).integrand) === ()
end

@testset "with_moments — an end-side moment on a menu-bearing primitive is the chain-end moment" begin
    mc = moments_at_end(_uniform_shock(); avg_wealth = :wealth)
    @test mc isa MarkovStage
    @test moment_names(mc) === (:avg_wealth,)
    backward!(mc, zeros(4, 2), NamedTuple())
    Λ_end = forward!(mc, fill(1 / 8, 4, 2))
    compute_moments!(mc, fill(1 / 8, 4, 2), NamedTuple())
    # Σ_w wealth · Σ_z (1/8) = (1+2+3+4) / 4 = 2.5
    @test moments(mc).avg_wealth ≈ 2.5 atol = 1e-12
    @test moments(mc).avg_wealth ≈ sum(_wealth_grid() .* Λ_end) atol = 1e-14
end

@testset "with_moments — several moments, menu order, constants and FromEnv integrands" begin
    mc = moments_at_end(_uniform_shock();
        K    = :wealth,
        N    = :income,
        mass = 1.0,
        s    = FromEnv(:scale),
    )
    @test moment_names(mc) === (:K, :N, :mass, :s)
    backward!(mc, zeros(4, 2), (; scale = 2.0))
    forward!(mc, fill(1 / 8, 4, 2))
    compute_moments!(mc, fill(1 / 8, 4, 2), (; scale = 2.0))
    (; K, N, mass, s) = moments(mc)
    @test K    ≈ 2.5 atol = 1e-12
    @test N    ≈ 1.0 atol = 1e-12
    @test mass ≈ 1.0 atol = 1e-12
    @test s    ≈ 2.0 atol = 1e-12
end

@testset "with_moments — an env-reading integrand is seated at compute_moments!, never by a sweep" begin
    # The integrand counts its own evaluations: a sweep that seated it would move the count.
    calls = Ref(0)
    mc = moments_at_end(IdentityStage(GriddedLayout(:wealth => GriddedContinuous([1.0, 2.0])));
                  scaled = (; wealth, env) -> (calls[] += 1; wealth * env.scale))
    step!(scale) = (backward!(mc, zeros(2), (; scale)); forward!(mc, [0.5, 0.5]);
                    compute_moments!(mc, [0.5, 0.5], (; scale)))
    step!(3.0)
    @test moments(mc).scaled ≈ 4.5 atol = 1e-12                # (1·0.5 + 2·0.5)·3
    step!(5.0)
    @test moments(mc).scaled ≈ 7.5 atol = 1e-12

    # The sweeps themselves refill nothing: an env-reading integrand is seated where it is evaluated.
    seated = calls[]
    backward!(mc, zeros(2), (; scale = 7.0))
    forward!(mc, [0.5, 0.5])
    @test calls[] == seated
    @test moments(mc).scaled ≈ 7.5 atol = 1e-12                # still seated at scale = 5
    compute_moments!(mc, [0.5, 0.5], (; scale = 7.0))
    @test moments(mc).scaled ≈ 10.5 atol = 1e-12

    # Seated at the env it was last seated at, the integrand is not evaluated again.
    seated = calls[]
    forward!(mc, [0.25, 0.75]); compute_moments!(mc, [0.25, 0.75], (; scale = 7.0))
    @test calls[] == seated
    @test moments(mc).scaled ≈ 12.25 atol = 1e-12             # (1·0.25 + 2·0.75)·7, paired anew
end

@testset "with_moments — `by` keeps axes: the vector sums to the scalar" begin
    mc = with_moments(_uniform_shock(); K = at_end(:wealth), K_by_z = at_end(:wealth; by = (:income,)),
                                         mass_by_wz = at_end(1.0; by = (:wealth, :income)))
    backward!(mc, zeros(4, 2), NamedTuple())
    Λ_end = forward!(mc, fill(1 / 8, 4, 2))
    compute_moments!(mc, fill(1 / 8, 4, 2), NamedTuple())
    (; K, K_by_z, mass_by_wz) = moments(mc)
    @test K_by_z isa Vector && length(K_by_z) == 2
    @test sum(K_by_z) ≈ K atol = 1e-12
    @test K_by_z ≈ vec(sum(_wealth_grid() .* Λ_end; dims = 1)) atol = 1e-12
    @test mass_by_wz ≈ Λ_end atol = 1e-14
end

@testset "compute_moments! — the fold `forward!` walks, paired instead of propagated" begin
    layout = _moments_layout()
    a = with_moments(_uniform_shock(layout); A_end = at_end(:wealth))
    b = with_moments(MarkovStage(layout; axis = :income, transition_matrix = [0.9 0.1; 0.2 0.8]);
                     B_start = at_start(:wealth), B_end = at_end(:wealth))
    chain   = a ∘ b
    Λ_start = reshape(collect(1.0:8.0) ./ 36, 4, 2)
    @test moment_names(chain) === (:A_end, :B_start, :B_end)   # chain-first, then the menu's order

    # Neither sweep evaluates a moment.
    backward!(chain, zeros(4, 2), NamedTuple())
    Λ_end = copy(forward!(chain, Λ_start))
    @test all(isnan, values(moments(chain)))

    @test compute_moments!(chain, Λ_start, NamedTuple()) === Λ_end_buffer(chain)
    (; A_end, B_start, B_end) = moments(chain)
    @test A_end   == B_start                                   # one boundary, paired once each side
    @test B_start ≈ sum(_wealth_grid() .* Λ_end_buffer(first(components(chain)))) atol = 1e-14
    @test B_end   ≈ sum(_wealth_grid() .* Λ_end) atol = 1e-14

    # A sweep at some other measure leaves the evaluated values alone.
    forward!(chain, fill(1 / 8, 4, 2))
    @test moments(chain).B_end == B_end

    # The value is the one its evaluation named, whatever the buffers were swept with since.
    compute_moments!(chain, fill(1 / 8, 4, 2), NamedTuple())
    @test moments(chain).B_start ≈ sum(_wealth_grid() .* Λ_end_buffer(first(components(chain)))) atol = 1e-14
end

@testset "with_moments — the duality identity holds through a menu-bearing primitive" begin
    mc = moments_at_end(_uniform_shock(); K = :wealth)
    V_end   = randn(4, 2)
    Λ_start = rand(4, 2)
    V_start = copy(backward!(mc, V_end, NamedTuple()))
    Λ_end   = copy(forward!(mc, Λ_start))
    @test sum(V_start .* Λ_start) ≈ sum(V_end .* Λ_end) atol = 1e-12

    dΛ_end = randn(4, 2)
    @test sum(forward_adjoint!(mc, dΛ_end) .* Λ_start) ≈ sum(dΛ_end .* Λ_end) atol = 1e-12
    dV_start = randn(4, 2)
    @test sum(backward_adjoint!(mc, dV_start) .* V_end) ≈ sum(dV_start .* V_start) atol = 1e-12
end

@testset "with_moments — name collisions error on re-attach and on ∘; a product's factors are free" begin
    @test_throws "already attached" with_moments(with_moments(_uniform_shock(); K = at_end(:wealth));
                                                 K = at_start(:wealth))
    a = moments_at_end(_uniform_shock(); K = :wealth)
    b = moments_at_start(_uniform_shock(); K = :wealth)
    @test_throws "emitted more than once" a ∘ b
    @test (a ∘ moments_at_end(_uniform_shock(); L = :wealth)) isa ChainStage

    # A product's factors carry their own menus (R9): a name on one factor alone reports that
    # factor's value, a name on several reports their sum, and the names need not agree.
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]), :group => Discrete([1]))
    f() = MarkovStage(layout; axis = :z, transition_matrix = [0.5 0.5; 0.5 0.5])
    one = product(moments_at_end(f(); K = :z), f(); axis = :group)
    two = product(moments_at_end(f(); K = :z), moments_at_end(f(); L = :z); axis = :group)
    @test moment_names(one) === (:K,) && moment_names(two) === (:K, :L)
    Λ = [0.25 0.25; 0.25 0.25]
    for p in (one, two)
        backward!(p, zeros(2, 2), NamedTuple()); forward!(p, Λ)
        compute_moments!(p, Λ, NamedTuple())
    end
    @test moments(one).K ≈ 0.5 atol = 1e-14                   # over its one factor alone
    @test moments(two).K ≈ 0.5 atol = 1e-14
    @test moments(two).L ≈ 0.5 atol = 1e-14
    both = product(moments_at_end(f(); K = :z), moments_at_end(f(); K = :z); axis = :group)
    backward!(both, zeros(2, 2), NamedTuple()); forward!(both, Λ)
    compute_moments!(both, Λ, NamedTuple())
    @test moments(both).K ≈ 1.0 atol = 1e-14                  # the two factors summed

    # The same rule spelled with `⊕`, on slices carrying unequal mass: the menu-bearing factor
    # reports its own slice, whose mass the sum over the whole product would not give.
    spelled  = f() ⊕ moments_at_end(f(); K = :z)
    Λ_uneven = [0.5 0.25; 0.5 0.75]
    backward!(spelled, zeros(2, 2), NamedTuple()); forward!(spelled, Λ_uneven)
    compute_moments!(spelled, Λ_uneven, NamedTuple())
    @test moments(spelled).K ≈ 1.0 atol = 1e-14
end

@testset "with_moments — `by` order: the kept axes come out in `by` order" begin
    mc = with_moments(_uniform_shock(); wz = at_end(:wealth; by = (:wealth, :income)),
                                         zw = at_end(:wealth; by = (:income, :wealth)))
    Λ_start = reshape(collect(1.0:8.0) ./ 36, 4, 2)
    backward!(mc, zeros(4, 2), NamedTuple())
    Λ_end = forward!(mc, Λ_start)
    compute_moments!(mc, Λ_start, NamedTuple())
    (; wz, zw) = moments(mc)
    @test size(wz) == (4, 2) && size(zw) == (2, 4)
    @test wz ≈ _wealth_grid() .* Λ_end atol = 1e-14
    @test zw == permutedims(wz)
    # Across a product, each factor's value is in `by` order, and the product axis — kept in `by` —
    # is the one the factors are concatenated along, at the position `by` gives it.
    layout = GriddedLayout(:wealth => GriddedContinuous([1.0, 2.0, 3.0]), :income => Discrete([0.5, 1.5]), :age => Discrete([1]))
    f  = with_moments(IdentityStage(layout); zw = at_end(:wealth; by = (:income, :wealth, :age)))
    hh = replicate_across(f, :age, 2)
    backward!(hh, zeros(3, 2, 2), NamedTuple())
    Λ = reshape(collect(1.0:12.0), 3, 2, 2)
    forward!(hh, Λ)
    compute_moments!(hh, Λ, NamedTuple())
    @test size(moments(hh).zw) == (2, 3, 2)
    @test moments(hh).zw[:, :, 2] ≈ permutedims([1.0, 2.0, 3.0] .* Λ[:, :, 2]) atol = 1e-14
end

@testset "with_moments — a moment reads NaN until its first pairing" begin
    mc = with_moments(_uniform_shock(); K = at_end(:wealth), K_by_z = at_end(:wealth; by = :income))
    @test isnan(moments(mc).K) && all(isnan, moments(mc).K_by_z)
    backward!(mc, zeros(4, 2), NamedTuple())
    forward!(mc, fill(1 / 8, 4, 2))
    @test isnan(moments(mc).K)                                 # swept, not yet evaluated
    compute_moments!(mc, fill(1 / 8, 4, 2), NamedTuple())
    @test moments(mc).K ≈ 2.5 atol = 1e-12
    @test isnan(moments(with_precision(mc, Float32)).K)        # a rebuild starts unpaired again
    @test isnan(moments(replicate_across(moments_at_end(IdentityStage(GriddedLayout(:age => Discrete([1]))); m = 1.0), :age, 3)).m)
end

@testset "with_moments — a FromEnv integrand's key is in the env slice; closure integrands are not introspected" begin
    sf = moments_at_end(_uniform_shock(); scaled = FromEnv(:scale))
    @test effective_env_slice(sf) === (:scale,)
    @test make_env(sf; scale = 2.0) === (; scale = 2.0)
    @test_throws "missing required env fields: [:scale]" make_env(sf)
    backward!(sf, zeros(4, 2), make_env(sf; scale = 2.0))
    forward!(sf, fill(1 / 8, 4, 2))
    compute_moments!(sf, fill(1 / 8, 4, 2), make_env(sf; scale = 2.0))
    @test moments(sf).scaled ≈ 2.0 atol = 1e-12
    @test effective_env_slice(moments_at_end(_uniform_shock();
                                             scaled = (; wealth, env) -> env.scale * wealth)) === ()
    @test effective_env_slice(moments_at_end(sf ∘ _uniform_shock(); m = 1.0)) === (:scale,)
end

@testset "with_moments — a `cell` integrand fans into every factor of a product" begin
    # A product persists nothing of its own; the menu descends into every factor, where each reads
    # its own persisted destination (R8).
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 0.5, 1.0]), :group => Discrete([1]))
    choose() = ContinuousArgmaxStage(layout; reward = (; before, after) -> -0.5 * (after - 0.5 * before)^2, axis = :wealth)
    ps       = product(choose(), choose(); axis = :group)
    @test keys(persisted(choose())) === (:destinations,) && persisted(ps) === (;)

    V_end = [log(1 + w) for w in [0.0, 0.5, 1.0]]
    Λ     = fill(1 / 3, 3)
    single = with_moments(choose(); k = at_start((; cell) -> cell.destinations))
    backward!(single, V_end, NamedTuple())
    forward!(single, Λ)
    compute_moments!(single, Λ, NamedTuple())
    k_ref = moments(single).k

    routed = with_moments(ps; k = at_start((; cell) -> cell.destinations))
    @test routed isa ProductStage
    backward!(routed, repeat(V_end, 1, 2), NamedTuple())
    forward!(routed, repeat(Λ, 1, 2))
    compute_moments!(routed, repeat(Λ, 1, 2), NamedTuple())
    @test moments(routed).k ≈ 2k_ref atol = 1e-12               # summed over the two factors

    # A `replicate_across` result takes the same path, since it too is a `ProductStage`; keeping the
    # product axis in `by` reports the factors concatenated instead of summed.
    rep    = replicate_across(choose(), :group, 3)
    routed_rep = with_moments(rep; k = at_start((; cell) -> cell.destinations; by = :group))
    backward!(routed_rep, repeat(V_end, 1, 3), NamedTuple())
    forward!(routed_rep, repeat(Λ, 1, 3))
    compute_moments!(routed_rep, repeat(Λ, 1, 3), NamedTuple())
    @test moments(routed_rep).k ≈ fill(k_ref, 3) atol = 1e-12

    @test with_moments(product(choose(), choose(); axis = :group);
                       W = at_start(:wealth)) isa ProductStage
end

@testset "with_moments — attaching more moments after the fact accumulates on the leaf, and rebuilds sweep through the drivers" begin
    layout = _moments_layout()
    w1 = moments_at_end(_uniform_shock(layout); K = :wealth)
    w2 = with_moments(w1; K2 = at_start(:wealth), K2_by = at_start(:wealth; by = :income))
    @test moment_names(w2) === (:K, :K2, :K2_by)
    D  = ForwardDiff.Dual{HSM.HhsLiftTag, Float64, 1}
    wd = with_eltype(w2, D)
    @test wd isa MarkovStage
    @test moment_names(wd) === moment_names(w2) && eltype(V_start_buffer(wd)) === D

    Λ0 = reshape(collect(1.0:8.0) ./ 36, 4, 2)
    tr = solve_transition_given_env_path!(w2, [NamedTuple(), NamedTuple()]; Λ_0 = Λ0, V_T = zeros(4, 2))
    @test length(tr.moments_path) == 2 && all(m -> keys(m) === (:K, :K2, :K2_by), tr.moments_path)
    @test tr.moments_path[1].K2 ≈ sum(_wealth_grid() .* Λ0) atol = 1e-14            # start-side: the mass entering
    @test tr.moments_path[1].K  ≈ sum(_wealth_grid() .* tr.Λ_path[2]) atol = 1e-14  # end-side: the mass leaving
    @test tr.moments_path[2].K2 ≈ tr.moments_path[1].K atol = 1e-14
    @test sum(tr.moments_path[1].K2_by) ≈ tr.moments_path[1].K2 atol = 1e-14
    ss = solve_steady_state_given_env!(w2, NamedTuple())
    @test ss.moments.K2 ≈ ss.moments.K atol = 1e-5                                   # one Λ iterate apart
end

@testset "with_moments — a Float32 block carries Float32 moments through the drivers" begin
    layout = HSM.with_eltype(_moments_layout(), Float32)      # precision is declared on the layout
    w32 = with_moments(MarkovStage(_uniform_shock().spec, layout, layout, Float32);
                        K = at_end(:wealth), K_by = at_end(:wealth; by = :income))
    @test eltype(V_start_buffer(w32)) === Float32
    chain32 = w32 ∘ IdentityStage(HSM.IdentityStageSpec(), layout, layout, Float32)
    tr = solve_transition_given_env_path!(chain32, [NamedTuple()]; Λ_0 = fill(1f0 / 8, 4, 2), V_T = zeros(Float32, 4, 2))
    @test tr.moments_path[1].K isa Float32 && tr.moments_path[1].K_by isa Vector{Float32}
    @test tr.moments_path[1].K ≈ 2.5f0 atol = 1e-6
    ss = solve_steady_state_given_env!(chain32, NamedTuple())
    @test ss.moments.K isa Float32
    @test ss.moments.K ≈ 2.5f0 atol = 1e-5
end

@testset "with_moments — a product sums its factors' moments, and concatenates a `by` on its axis" begin
    layout = GriddedLayout(:wealth => GriddedContinuous([1.0, 2.0, 3.0]), :age => Discrete([1]))
    f  = with_moments(IdentityStage(layout); K = at_end(:wealth), K_by_age = at_end(:wealth; by = :age),
                                             K_by_w = at_end(:wealth; by = :wealth))
    hh = replicate_across(f, :age, 3)
    @test moment_names(hh) === (:K, :K_by_age, :K_by_w)
    backward!(hh, zeros(3, 3), NamedTuple())
    Λ = reshape(collect(1.0:9.0), 3, 3)
    forward!(hh, Λ)
    compute_moments!(hh, Λ, NamedTuple())
    (; K, K_by_age, K_by_w) = moments(hh)
    per_age = vec(sum([1.0, 2.0, 3.0] .* Λ; dims = 1))
    @test K isa Float64
    @test K ≈ sum(per_age) atol = 1e-12                             # summed over the factors
    @test K_by_age isa Vector
    @test K_by_age ≈ per_age atol = 1e-12                           # concatenated along `:age`
    @test size(K_by_w) == (3,)
    @test K_by_w ≈ vec(sum([1.0, 2.0, 3.0] .* Λ; dims = 2)) atol = 1e-12   # summed cell by cell
    @test length(components(hh)) == 3                              # a product's sub-stages are its factors
end

@testset "moment_names / moments — primitives emit nothing; a chain collects chain-first" begin
    s = _uniform_shock()
    @test moment_names(s) === ()
    @test moments(s) === (;)
    chain = s ∘ moments_at_end(_uniform_shock(); A = :wealth) ∘ _uniform_shock()
    @test moment_names(chain) === (:A,)
end

@testset "with_moments — construction errors are by name" begin
    s = _uniform_shock()
    @test_throws "nor a reserved name (:cell,)" with_moments(s; C = at_start((; wealth, policy) -> wealth - policy))
    @test_throws "is not a layout axis"  with_moments(s; C = at_end((; housing) -> housing))
    @test_throws "axis :housing not found" with_moments(s; C = at_end(:wealth; by = :housing))
    @test_throws "names an axis more than once" with_moments(s; C = at_end(:wealth; by = (:income, :income)))
    am() = ArgmaxStage(GriddedLayout(:k => Discrete([1, 2])); reward = zeros(2, 2), axis = :k)

    # A cell lies on the layout entering the stage, so a moment reading one is declared `at_start`;
    # `at_end` is a side its data does not fit, and errors.
    @test with_moments(am(); C = at_start((; k, cell) -> k - cell.destinations)) isa ArgmaxStage
    @test_throws "declare it with `at_start`" with_moments(am(); C = at_end((; k, cell) -> k - cell.destinations))

    @test_throws "nor a reserved name (:cell,)" with_moments(am(); C = at_start((; consumption) -> consumption))
    @test_throws "the menu is empty"        with_moments(s)
    @test_throws "every moment must be"     with_moments(s; C = :wealth)

    # A rank-1 integrand is declared, not built: the keyword names the axis its fiber runs along and
    # the path that pairs it is a follow-up of the carriers-and-ops card.
    @test_throws "rank-1 integrand" with_moments(s; C = at_end(:wealth; fiber = :income))
    @test_throws "`fiber = :k`" with_moments(am(); C = at_start((; cell) -> cell.destinations; fiber = :k))

    # A `cell` integrand reads one layout, so a leaf that regrids has none to give it, and a
    # persisted name that shadows an axis has no room on the cell beside that axis's index.
    coarse = GriddedLayout(:k => Discrete([1, 2]))
    fine   = GriddedLayout(:k => Discrete([1, 2, 3]))
    @test_throws "regrids" with_moments(ArgmaxStage(coarse, fine; reward = zeros(3, 2), axis = :k);
                                        C = at_start((; cell) -> cell.destinations))
    shadowed = GriddedLayout(:k => Discrete([1, 2]), :destinations => Discrete([1]))
    @test_throws "already carries as an axis index" with_moments(
        ArgmaxStage(shadowed; reward = zeros(2, 2), axis = :k); C = at_start((; cell) -> cell.destinations))
end

@testset "with_moments — a regridding stage seats each side on its own layout" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0]),
        :taste  => Discrete([:a, :b, :c, :d, :e]),
    )
    stage = ForgetfulSumStage(layout; axis = :taste)
    w = with_moments(stage; W_start = at_start(:wealth; by = :taste), W_end = at_end(:wealth), mass = at_end(1.0; by = :taste))
    @test start_layout(w) == layout && layout_size(end_layout(w)) == (4, 1)
    @test_throws ArgumentError HSM.layout(w)
    Λ_start = rand(4, 5); Λ_start ./= sum(Λ_start)
    backward!(w, zeros(4, 1), nothing)
    Λ_end = forward!(w, Λ_start)
    compute_moments!(w, Λ_start, nothing)
    (; W_start, W_end, mass) = moments(w)
    @test length(W_start) == 5
    @test sum(W_start) ≈ W_end atol = 1e-12
    @test W_end ≈ sum([0.0, 1.0, 2.0, 3.0] .* Λ_end) atol = 1e-12
    @test length(mass) == 1
    @test only(mass) ≈ 1.0 atol = 1e-12
end

@testset "with_moments — a primitive with an attached menu behaves like an ordinary primitive stage" begin
    ue = moments_at_end(UtilityStage(GriddedLayout(:x => Discrete([1, 2])); utility = FromEnv(:u)); m = 1.0)
    @test effective_env_slice(ue) === (:u,)

    layout = GriddedLayout(:k => Discrete([1, 2, 3, 4]))
    am = with_moments(ArgmaxStage(layout; reward = [i == j ? 0.0 : -1.0 for i in 1:4, j in 1:4], axis = :k);
                  k_next = at_start((; cell) -> cell.destinations))
    @test keys(persisted(am)) === (:destinations,)
    @test HSM._wrong_object_names(am.spec) === (:ArgmaxStageSpec,)
    backward!(am, [0.4, 0.1, 0.9, 0.2], NamedTuple())
    forward!(am, [0.1, 0.2, 0.3, 0.4])
    compute_moments!(am, [0.1, 0.2, 0.3, 0.4], NamedTuple())
    # An argmax leaf persists the destination index; on this `Discrete([1, 2, 3, 4])` axis the index
    # and the level coincide, and the stay-put argmax gives k itself.
    @test moments(am).k_next ≈ sum([1, 2, 3, 4] .* [0.1, 0.2, 0.3, 0.4]) atol = 1e-12
end

@testset "with_eltype — rebuilds a menu-bearing stage at the new eltype, menu intact" begin
    chain = _uniform_shock() ∘ with_moments(_uniform_shock(); K = at_end(:wealth), K_by_z = at_end(:wealth; by = :income))
    D  = ForwardDiff.Dual{HSM.HhsLiftTag, Float64, 1}
    cd = with_eltype(chain, D)
    @test cd isa ChainStage && moment_names(cd) === moment_names(chain)
    @test cd.buffer.stages[2] isa MarkovStage
    @test eltype(V_start_buffer(cd.buffer.stages[2])) === D
    backward!(cd, zeros(D, 4, 2), NamedTuple())
    forward!(cd, D.(fill(1 / 8, 4, 2)))
    compute_moments!(cd, D.(fill(1 / 8, 4, 2)), NamedTuple())
    (; K, K_by_z) = moments(cd)
    @test K isa D
    @test ForwardDiff.value(K) ≈ 2.5 atol = 1e-12
    @test K_by_z isa Vector{D}

    lifted = lift_jacobian(moments_at_end(_uniform_shock(); K = :wealth); n_dual = 1)
    @test lifted isa MarkovStage
    @test eltype(V_start_buffer(lifted)) <: ForwardDiff.Dual
end

@testset "compute_moments! — a missing `env` is refused by name" begin
    inner = moments_at_end(_uniform_shock(); K = :wealth) ∘ _uniform_shock()
    outer = inner ∘ _uniform_shock()
    @test compute_moments!(outer, fill(1 / 8, 4, 2), NamedTuple()) === HSM.Λ_end_buffer(outer)

    # `compute_moments!` is where an integrand is seated, so it needs the `env` the sweeps ran at.
    scaled = moments_at_end(HSM.MarkovStage(_moments_layout(); axis = :income,
                                            transition_matrix = FromEnv(:P)); K = :wealth)
    @test_throws "cannot be seated without one" compute_moments!(scaled, fill(1 / 8, 4, 2))
end

@testset "with_moments — a `cell` integrand's fill is the reference loop, cell for cell" begin
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 0.5, 1.0, 1.5]), :income => Discrete([0.6, 1.4]))
    stage  = ContinuousArgmaxStage(layout;
                                   reward = (; before, after, income) -> -0.5 * (after - 0.4 * before * income)^2,
                                   axis   = :wealth)
    y(; wealth, cell) = wealth * cell.V_end + cell.destinations - cell.income
    w = with_moments(stage; C = at_start(y))

    V_end = [0.3 * a + 0.1 * z for a in 1:4, z in 1:2]
    Λ = rand(4, 2); Λ ./= sum(Λ)
    backward!(w, V_end, NamedTuple())
    forward!(w, Λ)
    compute_moments!(w, Λ, NamedTuple())

    grid = axis_grid(layout, :wealth)
    dest = Array(persisted(w).destinations)
    ref  = [y(; wealth = grid[i],
               cell = (; wealth = i, income = j, V_end = V_end[i, j], destinations = dest[i, j]))
            for i in 1:4, j in 1:2]
    @test w.moments[:C].field.data ≈ ref atol = 1e-14
    @test moments(w).C ≈ sum(ref .* Λ) atol = 1e-14
end

@testset "with_moments — `cell.<axis>` is the index, and the bare keyword the level" begin
    layout   = GriddedLayout(:wealth => GriddedContinuous([2.0, 4.0, 8.0]), :group => Discrete([1]))
    choose() = ContinuousArgmaxStage(layout; reward = (; before, after) -> -0.5 * (after - 0.5 * before)^2, axis = :wealth)
    w = with_moments(choose(); idx = at_start((; cell) -> float(cell.wealth)),
                               gap = at_start((; wealth, cell) -> wealth - float(cell.wealth)))
    V_end = reshape([log(1 + a) for a in [2.0, 4.0, 8.0]], 3, 1)
    Λ     = reshape([0.2, 0.3, 0.5], 3, 1)
    backward!(w, V_end, NamedTuple()); forward!(w, Λ); compute_moments!(w, Λ, NamedTuple())
    @test moments(w).idx ≈ 0.2 * 1 + 0.3 * 2 + 0.5 * 3 atol = 1e-14
    @test moments(w).gap ≈ 0.2 * (2.0 - 1) + 0.3 * (4.0 - 2) + 0.5 * (8.0 - 3) atol = 1e-14

    # A product builds every factor with the product axis at one level, so `cell` reads the index on
    # that factor's own layout: 1 along the axis the factors are concatenated on.
    rep = with_moments(replicate_across(choose(), :group, 3); g = at_start((; cell) -> float(cell.group)))
    V3, Λ3 = repeat(V_end, 1, 3), repeat(Λ, 1, 3)
    backward!(rep, V3, NamedTuple()); forward!(rep, Λ3); compute_moments!(rep, Λ3, NamedTuple())
    @test moments(rep).g ≈ 3.0 atol = 1e-14                     # 1 on each factor, summed over three
end

@testset "with_moments — a `cell` integrand reads the `V_end` its own sweep ran at" begin
    # The value iteration writes its converged step back over its own iterate, so the array the
    # chain's last component received as `V_end` holds the converged `V_start` by the time
    # `compute_moments!` runs. The moment reads the copy the sweep retained, one iterate behind.
    layout = _moments_layout()
    head   = UtilityStage(layout; utility = (; income) -> income)
    tail   = with_moments(TimeDiscountingStage(layout; β = 0.9); VE = at_start((; cell) -> cell.V_end))
    chain  = head ∘ tail
    tol    = 1e-2                                              # loose, so one iterate is a visible step
    res    = solve_steady_state_given_env!(chain, NamedTuple(); vfi_tol = tol)

    Λ_tail   = Λ_end_buffer(first(components(chain)))          # the measure reaching the emitting leaf
    converged = sum(res.V .* Λ_tail)
    @test !isapprox(res.moments.VE, converged; atol = 1e-12)   # not the iterate the driver kept
    @test isapprox(res.moments.VE, converged; atol = 2tol)     # one backward step behind it

    # Read directly, the identity is exact: the moment is the boundary its own sweep ran at.
    V_probe = res.V .+ 0.25
    backward!(chain, V_probe, NamedTuple())
    Λ_start = fill(1 / 8, 4, 2)
    forward!(chain, Λ_start)
    compute_moments!(chain, Λ_start, NamedTuple())
    @test moments(chain).VE ≈ sum(V_probe .* Λ_end_buffer(first(components(chain)))) atol = 1e-14
end

@testset "with_moments — `<axis>_next` is the position the leaf lands each cell at, as a value" begin
    layout = _moments_layout()
    Λ      = fill(1 / 8, 4, 2)
    paired(stage, V_end) = (backward!(stage, V_end, NamedTuple()); forward!(stage, Λ); compute_moments!(stage, Λ, NamedTuple()); moments(stage))

    # A continuous choice and a deterministic move store the position itself, as `cell` carries it.
    save = with_moments(ContinuousArgmaxStage(layout; reward = (; before, after) -> -(after - before / 2)^2, axis = :wealth);
                        n = at_start((; wealth_next) -> wealth_next), c = at_start((; cell) -> cell.destinations),
                        both = at_start((; wealth_next, cell) -> wealth_next - cell.destinations))
    (; n, c, both) = paired(save, zeros(4, 2))
    @test n ≈ c atol = 1e-14
    @test both == 0
    halve = with_moments(DeterministicContinuousStage(layout; destination = (; wealth) -> wealth / 2, axis = :wealth);
                         n = at_start((; wealth, wealth_next) -> wealth - wealth_next))
    @test paired(halve, zeros(4, 2)).n ≈ sum((_wealth_grid() ./ 2) .* Λ) atol = 1e-14

    # A discrete argmax stores an index; `<axis>_next` reads the level it indexes.
    levels = [10.0, 20.0, 30.0, 40.0]
    stay   = with_moments(ArgmaxStage(GriddedLayout(:k => Discrete(levels)); reward = [i == j ? 0.0 : -1.0 for i in 1:4, j in 1:4], axis = :k);
                          n = at_start((; k_next) -> k_next))
    backward!(stay, zeros(4), NamedTuple()); forward!(stay, fill(0.25, 4)); compute_moments!(stay, fill(0.25, 4), NamedTuple())
    @test moments(stay).n ≈ 25.0 atol = 1e-12
    @inferred HSM._cell_operands(stay, zeros(4))                # the name folds from the layout's type

    # A stochastic leaf lands a cell at no one position, and the name is no keyword it serves.
    @test_throws "nor a reserved name (:cell,)" with_moments(_uniform_shock(); n = at_start((; wealth_next) -> wealth_next))
    @test_throws "nor a reserved name (:cell,)" with_moments(save; m = at_start((; income_next) -> income_next))
end

@testset "integrands — a state function tabulated on the start layout, never paired" begin
    # A mixing leaf's θ* read as a policy, through the solver, beside a moment; the integrand rides
    # `with_moments` routing, `∘`, `with_precision` and relocation.
    layout = GriddedLayout(:x => Discrete([1.0, 2.0, 3.0]))
    K_A    = [0.9 0.1 0.0; 0.1 0.8 0.1; 0.0 0.1 0.9]
    K_B    = [0.5 0.25 0.25; 0.25 0.5 0.25; 0.25 0.25 0.5]
    mix    = MixingStage(layout; axis = :x, K_A, K_B, cost_scale = 0.5)
    hh     = with_moments(mix ∘ UtilityStage(layout; utility = (; x) -> x) ∘ TimeDiscountingStage(layout; β = 0.9);
                          share = policy((; cell) -> cell.θstar), X = at_start(:x))
    res = solve_steady_state_given_env!(hh, NamedTuple())
    θ   = persisted(first(components(hh))).θstar
    @test keys(res.moments) === (:X,) && moment_names(hh) === (:X,)
    @test res.integrands.share == θ && res.policies === res.integrands
    @test policies(hh).share == θ && size(θ) == (3,) && any(>(0), θ)
    @test integrand === policy && integrands === policies
    @test_throws "already attached" with_moments(hh; X = integrand(:x))
    @test_throws "already attached" with_moments(hh; share = at_start(:x))
    @test_throws "emitted more than once" with_moments(mix; share = policy(:x)) ∘ with_moments(mix; share = policy(:x))
    h32 = with_precision(hh, Float32)
    @test keys(integrands(h32)) === (:share,) && eltype(integrands(h32).share) === Float32
    @test solve_steady_state_given_env!(h32, NamedTuple()).policies.share ≈ θ atol = 1e-5
    @test integrands(to_host(to_device(hh, Array))).share == θ

    # `stage = :last` routes the policy to a chain's last component, the mixing leaf here, on its start layout.
    tail = with_moments(UtilityStage(layout; utility = (; x) -> x) ∘ TimeDiscountingStage(layout; β = 0.9) ∘ mix;
                        share = policy((; cell) -> cell.θstar; stage = :last))
    @test solve_steady_state_given_env!(tail, NamedTuple()).policies.share == persisted(components(tail)[end]).θstar
    @test keys(moments(tail)) === () && policy(:x; stage = :last).side === :end
    @test_throws "`stage` is `:first` or `:last`" policy(:x; stage = :middle)

    # A discrete argmax's `<axis>_next` reads the chosen level; one moving up a level gives the next grid value.
    levels = [10.0, 20.0, 30.0, 40.0]
    up     = with_moments(ArgmaxStage(GriddedLayout(:k => Discrete(levels)); reward = [j == min(i + 1, 4) ? 0.0 : -1.0 for j in 1:4, i in 1:4], axis = :k);
                          k_next = policy((; k_next) -> k_next), K = at_start(:k))
    backward!(up, zeros(4), NamedTuple()); forward!(up, fill(0.25, 4)); compute_moments!(up, fill(0.25, 4), NamedTuple())
    @test policies(up).k_next == [20.0, 30.0, 40.0, 40.0]
    @test moments(up) === (; K = 25.0)

    # An integrand of an axis alone is its compact field, broadcast to the full start layout.
    sh = with_moments(_uniform_shock(); w = integrand(:wealth))
    backward!(sh, zeros(4, 2), NamedTuple()); forward!(sh, fill(1 / 8, 4, 2)); compute_moments!(sh, fill(1 / 8, 4, 2), NamedTuple())
    @test integrands(sh).w == repeat(_wealth_grid(), 1, 2) && moments(sh) === (;)

    # Across a product each factor tabulates its own slice, concatenated along the product axis.
    pl     = GriddedLayout(:wealth => GriddedContinuous([0.0, 0.5, 1.0]), :group => Discrete([1]))
    choose() = ContinuousArgmaxStage(pl; reward = (; before, after) -> -0.5 * (after - 0.5 * before)^2, axis = :wealth)
    ps     = with_moments(product(choose(), choose(); axis = :group); a = policy((; wealth_next) -> wealth_next))
    V_end  = repeat([log(1 + w) for w in [0.0, 0.5, 1.0]], 1, 2)
    backward!(ps, V_end, NamedTuple()); forward!(ps, fill(1 / 6, 3, 2)); compute_moments!(ps, fill(1 / 6, 3, 2), NamedTuple())
    dest = persisted(first(components(ps))).destinations
    @test integrands(ps).a ≈ repeat(vec(dest), 1, 2) atol = 1e-14
    @test moment_names(ps) === ()
    @test_throws "only 1 of 2 factors" product(with_moments(choose(); a = policy(:wealth)), choose(); axis = :group)
    @test_throws "an integrand in another" product(with_moments(choose(); a = at_start(:wealth; by = (:wealth, :group))),
                                                   with_moments(choose(); a = policy(:wealth)); axis = :group)

    # A regridding stage tabulates persisted arrays on its start layout; `V_end` lies on the other grid.
    coarse = GriddedLayout(:k => Discrete([1, 2]))
    fine   = GriddedLayout(:k => Discrete([1, 2, 3]))
    rg     = with_moments(ArgmaxStage(coarse, fine; reward = [3.0 0.0; 0.0 3.0; 1.0 1.0], axis = :k);
                          d = policy((; cell) -> cell.destinations), n = policy((; k_next) -> k_next))
    backward!(rg, zeros(3), NamedTuple()); forward!(rg, [0.5, 0.5]); compute_moments!(rg, [0.5, 0.5], NamedTuple())
    @test integrands(rg).d == Array(persisted(rg).destinations) == [1, 2] && integrands(rg).n == [1, 2]
    rv = with_moments(rg; v = policy((; cell) -> cell.V_end))
    backward!(rv, zeros(3), NamedTuple())
    @test_throws "no field" compute_moments!(rv, [0.5, 0.5], NamedTuple())
    @test_throws "regrids" with_moments(rg; m = at_start((; cell) -> cell.destinations))
end
