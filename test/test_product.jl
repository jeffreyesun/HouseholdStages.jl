using Test
using HouseholdStages

# ProductStage operates along a PRE-EXISTING singleton axis (resized 1 → n), not an appended one —
# the fixed-layout invariant. Every factor's layout carries the product axis at size 1; the product
# resizes it to the number of factors, one factor per slice (at any axis position).

# Each product-axis slice equals the component run standalone (on a size-1 slice, with i:i to keep
# the axis), for a linear factor and for a choosing one, with per-component mass conservation. The
# linear pair carries no flow payoff, so it also states duality; the choosing pair states instead
# that each factor seats a policy of its own.
@testset "product — fused slices match standalone components" begin
    layout  = GriddedLayout(:z => Discrete([0.5, 1.5]), :group => Discrete([1]))
    factors = (
        (name = "MarkovStage", linear = true,
         build = () -> MarkovStage(layout; axis = :z, transition_matrix = [0.7 0.3; 0.3 0.7])),
        (name = "ArgmaxStage", linear = false,                 # M[after, before] = value[after]
         build = () -> ArgmaxStage(layout; axis = :z, reward = [1.0 1.0; 2.0 2.0])),
    )

    for case in factors
        @testset "$(case.name) factors" begin
            s1, s2 = case.build(), case.build()
            ps = product(s1, s2; axis = :group)

            V_end   = randn(2, 2)
            V_start = backward!(ps, V_end, NamedTuple())
            @test V_start[:, 1:1] ≈ backward!(s1, V_end[:, 1:1], NamedTuple())
            @test V_start[:, 2:2] ≈ backward!(s2, V_end[:, 2:2], NamedTuple())

            Λ_start = rand(2, 2)
            Λ_start[:, 1] ./= sum(Λ_start[:, 1]); Λ_start[:, 2] ./= sum(Λ_start[:, 2])
            Λ_end = forward!(ps, Λ_start)
            @test Λ_end[:, 1:1] ≈ forward!(s1, Λ_start[:, 1:1])
            @test Λ_end[:, 2:2] ≈ forward!(s2, Λ_start[:, 2:2])
            @test sum(Λ_end[:, 1]) ≈ 1.0 atol = 1e-12
            @test sum(Λ_end[:, 2]) ≈ 1.0 atol = 1e-12

            if case.linear
                @test sum(V_start .* Λ_start) ≈ sum(V_end .* Λ_end) atol = 1e-12
            else
                @test persisted(ps.buffer.components[1]).destinations isa Array
            end
        end
    end
end

@testset "product — along a NON-final axis (group first)" begin
    # The product axis need not be last: here :group is the FIRST layout axis.
    layout = GriddedLayout(:group => Discrete([1]), :z => Discrete([0.5, 1.5]))
    P = [0.7 0.3; 0.3 0.7]
    s1 = MarkovStage(layout; axis = :z, transition_matrix = P)
    s2 = MarkovStage(layout; axis = :z, transition_matrix = P)
    ps = product(s1, s2; axis = :group)
    @test layout_size(start_layout(ps)) == (2, 2)        # (group, z)

    V_end = randn(2, 2)
    V_start = backward!(ps, V_end, NamedTuple())
    @test V_start[1:1, :] ≈ backward!(s1, V_end[1:1, :], nothing)
    @test V_start[2:2, :] ≈ backward!(s2, V_end[2:2, :], nothing)
    Λ_start = rand(2, 2)
    Λ_end = forward!(ps, Λ_start)
    @test sum(Λ_end) ≈ sum(Λ_start) atol = 1e-12
end

@testset "product — ForgetfulSumStage components fuse correctly" begin
    layout = GriddedLayout(
        :w => GriddedContinuous([0.0, 1.0, 2.0]),
        :t => Discrete([:a, :b]),
        :group => Discrete([1]),
    )
    s1 = ForgetfulSumStage(layout; axis = :t)
    s2 = ForgetfulSumStage(layout; axis = :t)
    ps = product(s1, s2; axis = :group)
    pdim = 3                                            # :group axis position

    V_end = randn(layout_size(end_layout(ps)))      # (w, t = 1, group = 2)
    V_start = backward!(ps, V_end, NamedTuple())
    @test selectdim(V_start, pdim, 1:1) ≈ backward!(s1, selectdim(V_end, pdim, 1:1), nothing)
    @test selectdim(V_start, pdim, 2:2) ≈ backward!(s2, selectdim(V_end, pdim, 2:2), nothing)

    Λ_start = rand(layout_size(start_layout(ps))...)   # (w, t, group)
    Λ_end = forward!(ps, Λ_start)
    @test selectdim(Λ_end, pdim, 1:1) ≈ forward!(s1, copy(selectdim(Λ_start, pdim, 1:1)))
    @test selectdim(Λ_end, pdim, 2:2) ≈ forward!(s2, copy(selectdim(Λ_start, pdim, 2:2)))
    @test isapprox(sum(Λ_end), sum(Λ_start); atol = 1e-12)
end

@testset "product — heterogeneous factors run side by side" begin
    # Factors need only agree on their two layouts; their specs are free to differ.
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]), :group => Discrete([1]))
    P = [0.5 0.5; 0.5 0.5]
    s1 = MarkovStage(layout; axis = :z, transition_matrix = P)
    s2 = IdentityStage(layout)
    ps = product(s1, s2; axis = :group)

    V_end = randn(2, 2)
    V_start = backward!(ps, V_end, NamedTuple())
    @test V_start[:, 1:1] ≈ backward!(s1, V_end[:, 1:1], NamedTuple())
    @test V_start[:, 2:2] ≈ V_end[:, 2:2]

    Λ_start = rand(2, 2)
    Λ_end   = forward!(ps, Λ_start)
    @test Λ_end[:, 2:2] ≈ Λ_start[:, 2:2]            # the identity factor passes its own slice on
    @test sum(Λ_end) ≈ sum(Λ_start) atol = 1e-12
end

@testset "product — missing product axis errors (no introduce)" begin
    # The product axis must exist at size 1 in the factors; a missing one is rejected (no introduce).
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]))   # no :group axis
    P = [0.5 0.5; 0.5 0.5]
    s = MarkovStage(layout; axis = :z, transition_matrix = P)
    @test_throws ArgumentError product(s, s; axis = :group)
end

@testset "product — env slice unions component slices" begin
    layout = GriddedLayout(:a => Discrete([1, 2]), :age => Discrete([1]))
    C  = [0.0 0.5; 0.5 0.0]
    s1 = LogitChoiceStage(layout; axis = :a, cost_matrix = C, ε = FromEnv(:ξ1))
    s2 = LogitChoiceStage(layout; axis = :a, cost_matrix = C, ε = FromEnv(:ξ2))
    ps = product(s1, s2; axis = :age)
    slice = effective_env_slice(ps)
    @test :ξ1 in slice
    @test :ξ2 in slice
end

# R9 — a product's moments are its factors' combined at the read #
#----------------------------------------------------------------#

_prod_layout() = GriddedLayout(:z => Discrete([0.5, 1.5]), :group => Discrete([1]))
_prod_shock()  = MarkovStage(_prod_layout(); axis = :z, transition_matrix = [0.5 0.5; 0.5 0.5])

"A discounted logit leg on `:z` whose scale rides `env`, so a derivative service has something to differentiate."
_prod_leg() = LogitChoiceStage(_prod_layout(); axis = :z, cost_matrix = [0.0 0.3; 0.8 0.0],
                               ε = FromEnv(:ε)) ∘ TimeDiscountingStage(_prod_layout(); β = 0.9)

@testset "product — a factor's scalar moment reaches all three derivative services" begin
    leg() = with_moments(_prod_leg(); K = at_end(:z))
    env   = (; ε = 0.5)

    two = product(leg(), leg(); axis = :group)
    g2  = compute_steady_state_gradient(two, env; inputs = (:ε,), outputs = (:K,))[(:ε, :K)]
    @test isfinite(g2) && g2 != 0.0

    # Half the factors carry the moment, so half the gradient (R9: summed over those alone).
    one = product(leg(), _prod_leg(); axis = :group)
    g1  = compute_steady_state_gradient(one, env; inputs = (:ε,), outputs = (:K,))[(:ε, :K)]
    @test g1 ≈ g2 / 2 rtol = 1e-6

    # The fake-news column agrees with the direct method's, which embeds each factor's own seed.
    p   = product(leg(), leg(); axis = :group)
    res = solve_steady_state_given_env!(p, env)
    J   = compute_fake_news_ssj(p, env, 3; inputs = (:ε,), outputs = (:K,))
    ∂   = compute_direct_ssj(p, fill(env, 3); input = :ε, s = 1, Λ_0 = res.Λ, V_T = res.V)
    @test J[:, 1] ≈ ∂.K rtol = 1e-5
end

@testset "product — the factors declare one `by` per name, and a product-axis `by` on every factor" begin
    scalar() = with_moments(_prod_shock(); U = at_end(:z))
    by_z()   = with_moments(_prod_shock(); U = at_end(:z; by = :z))
    by_grp() = with_moments(_prod_shock(); U = at_end(:z; by = :group))

    @test_throws "different `by`" product(scalar(), by_z(); axis = :group)
    @test_throws "different `by`" product(by_z(), scalar(); axis = :group)
    @test_throws "keeps the product axis" product(by_grp(), _prod_shock(); axis = :group)
    @test_throws "keeps the product axis" product(_prod_shock(), by_grp(); axis = :group)

    # Agreeing factors build, and a product-axis `by` on every factor reads one level per factor.
    p = product(by_grp(), by_grp(); axis = :group)
    Λ = [0.5 0.25; 0.5 0.75]
    backward!(p, zeros(2, 2), NamedTuple())
    forward!(p, Λ)
    compute_moments!(p, Λ, NamedTuple())
    @test length(moments(p).U) == 2
end

@testset "product — a factor sees its own level of the product axis" begin
    layout(c) = GriddedLayout(:z => Discrete([0.5, 1.5]), :group => Discrete([c]))
    leg(c)    = moments_at_end(MarkovStage(layout(c); axis = :z, transition_matrix = [0.5 0.5; 0.5 0.5]);
                               g = (; group) -> group)
    read!(p, n) = (Λ = fill(1 / 2n, 2, n); backward!(p, zeros(2, n), NamedTuple());
                   forward!(p, Λ); compute_moments!(p, Λ, NamedTuple()); moments(p).g)

    @test read!(product(leg(7.0), leg(7.0); axis = :group), 2) ≈ 1.5 atol = 1e-14   # (1 + 2)/2
    @test read!(product(leg(1), leg(1); axis = :group, levels = [7.0, 9.0]), 2) ≈ 8.0 atol = 1e-14
    @test read!(⊕(leg(1), leg(1); levels = [3, 5]), 2) ≈ 4.0 atol = 1e-14
    @test read!(replicate_across(leg(1), :group, 3; levels = [2.0, 4.0, 6.0]), 3) ≈ 4.0 atol = 1e-14

    reps = replicate_across(leg(1), :group, 5)        # one object, N copies along the product axis
    @test reps.spec.axis === :group && length(reps.spec.components) == 5
    @test layout_size(start_layout(reps)) == (2, 5)

    p = product(leg(1), leg(1); axis = :group, levels = [7.0, 9.0])
    @test axis_grid(start_layout(p), :group) == [7.0, 9.0]
    @test map(c -> axis_grid(start_layout(c), :group), components(p)) == ([7.0], [9.0])
    @test_throws "take 2 levels" product(leg(1), leg(1); axis = :group, levels = [1, 2, 3])
end

@testset "product — a chain factor is relevelled through its interior too" begin
    # A chain factor is rebuilt around the interior boundaries the product cannot derive from its
    # own two ends. Those boundaries carry the product axis, so the splice moves them onto the
    # factor's level; without that the leaf after the first regrid refuses its two layouts (R6).
    layout(c) = GriddedLayout(:group => Discrete([c]), :x => Discrete([1.0, 2.0, 3.0]))
    chain(c)  = ForgetfulSumStage(layout(c); axis = :x) ∘
                MarkovStage(resize_axis(layout(c), :x, 1), layout(c); axis = :x,
                            transition_matrix = fill(1 / 3, 3, 1))

    for c in (1, 1.0, 3, 7.0)                       # any declared coordinate, not only 1
        p = chain(c) ⊕ chain(c)
        @test layout_size(start_layout(p)) == (2, 3)
        @test map(c -> axis_grid(start_layout(c), :group), components(p)) == ([1], [2])
        @test all(k -> all(l -> axis_grid(l, :group) == [k], HouseholdStages.boundaries(components(p)[k])), 1:2)
        Λ = fill(1 / 6, 2, 3)
        backward!(p, zeros(2, 3), NamedTuple())
        @test sum(forward!(p, Λ)) ≈ 1.0 atol = 1e-12
    end
end
