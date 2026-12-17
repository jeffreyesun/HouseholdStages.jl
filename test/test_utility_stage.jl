using Test
using HouseholdStages
using ForwardDiff: ForwardDiff, Dual

@testset "UtilityStage — backward adds u(s) to V_end, and rides the ∘ ordering" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0]),
        :income => Discrete([0.5, 1.0]),
    )
    u = (; wealth, env) -> wealth + env.bonus
    stage = UtilityStage(layout; utility = u)

    V_end = zeros(3, 2)
    env = (bonus = 10.0,)
    V_start = backward!(stage, V_end, env)

    # u(s) = cell.wealth + 10 (since V_end = 0).
    @test V_start[1, 1] ≈ 10.0     # wealth = 0
    @test V_start[2, 1] ≈ 11.0     # wealth = 1
    @test V_start[3, 1] ≈ 12.0     # wealth = 2
    @test V_start[1, 2] ≈ 10.0     # wealth = 0 (income axis doesn't enter u)

    # A dep-only closure on its own axis: the utility adds to a non-zero V_end.
    z_layout = GriddedLayout(:z => Discrete([1, 2, 3]))
    z_stage  = UtilityStage(z_layout; utility = (; z) -> Float64(z))
    @test backward!(z_stage, [10.0, 20.0, 30.0], NamedTuple()) ≈ [11.0, 22.0, 33.0]

    # `∘` is left-to-right time-ordered, so the backward sweep runs the rightmost stage (the
    # utility) first: V_start = P·u, not u + P·0.
    P = [0.7 0.3; 0.3 0.7]
    zz = GriddedLayout(:z => Discrete([0.5, 1.5]))
    chain = MarkovStage(zz; axis = :z, transition_matrix = P) ∘
            UtilityStage(zz; utility = (; z) -> z)
    @test backward!(chain, zeros(2), NamedTuple()) ≈ P * [0.5, 1.5]   # = [0.8, 1.2]
end

@testset "UtilityStage — forward is identity on Λ" begin
    layout = GriddedLayout(
        :w => GriddedContinuous([0.0, 0.5, 1.0]),
        :z => Discrete([:a, :b]),
    )
    u = (;) -> 1.0   # any utility; forward shouldn't read it
    stage = UtilityStage(layout; utility = u)

    Λ_start = rand(3, 2); Λ_start ./= sum(Λ_start)
    Λ_end = forward!(stage, Λ_start)
    @test Λ_end == Λ_start
    @test Λ_end !== Λ_start    # written into the stage's buffer
end

@testset "UtilityStage — effective_env_slice is empty (no introspection)" begin
    layout = GriddedLayout(:z => Discrete([1, 2]))
    u = (; z, env) -> env.σ * z
    stage = UtilityStage(layout; utility = u)
    @test effective_env_slice(stage) == ()

    stage_nodeps = UtilityStage(layout; utility = (;) -> 0.0)
    @test effective_env_slice(stage_nodeps) == ()
end

@testset "UtilityStage — Dual-typed buffer rebuild for AD" begin
    layout = GriddedLayout(:z => Discrete([1, 2, 3]))
    u = (; z, env) -> Float64(z) * env.a
    stage = UtilityStage(layout; utility = u)

    DualT = ForwardDiff.Dual{Nothing, Float64, 1}
    stage_dual = with_eltype(stage, DualT)
    @test eltype(stage_dual.scratch.V_start) <: ForwardDiff.Dual
    @test eltype(stage_dual.scratch.Λ_end)   <: ForwardDiff.Dual

    V_end_dual = zeros(DualT, 3)
    env_dual   = (a = DualT(2.0, ForwardDiff.Partials((1.0,))),)
    V_start    = backward!(stage_dual, V_end_dual, env_dual)
    @test [ForwardDiff.partials(V_start[i], 1) for i in 1:3] == [1.0, 2.0, 3.0]
end
