using Test
using HouseholdStages

@testset "resolve — a FromEnv reads its key out of env; a missing key throws" begin
    @test resolve(FromEnv(:foo), (foo = 0.5,)) === 0.5
    @test resolve(FromEnv(:n),   (n = 7,)) === 7
    @test_throws Exception resolve(FromEnv(:missing), (other = 1.0,))
end

@testset "static_env_deps defaults to empty NamedTuple" begin
    @test static_env_deps(HouseholdStages.MarkovStageSpec) === NamedTuple()
    @test static_env_deps(HouseholdStages.ArgmaxStageSpec) === NamedTuple()
    @test static_env_deps(HouseholdStages.LogitChoiceStageSpec) === NamedTuple()
    @test static_env_deps(HouseholdStages.IdentityStageSpec) === NamedTuple()
    @test static_env_deps(HouseholdStages.PointwiseScaleSpec) === NamedTuple()
    @test static_env_deps(HouseholdStages.UtilityStageSpec) === NamedTuple()
end

@testset "validate_env catches missing env keys" begin
    layout = GriddedLayout(:a => Discrete([1, 2]))
    stage = LogitChoiceStage(layout;
        axis = :a,
        cost_matrix = [0.0 0.5; 0.5 0.0],
        ε           = FromEnv(:ξ),
    )
    @test_throws ErrorException validate_env(stage, NamedTuple())
    @test validate_env(stage, (ξ = 0.5,)) === nothing
end

@testset "effective_env_slice — calibrated vs env-resolved by value type; closure reads stay out" begin
    # Pure-Symbol label fields (like `choice_axis = :a`) are not env-resolved;
    # the discrimination is by value type — `isa FromEnv` marks env-resolution,
    # everything else (including pure Symbols) is a literal.
    layout = GriddedLayout(:a => Discrete([1, 2]))
    calibrated = LogitChoiceStage(layout;
        axis = :a,
        cost_matrix = [0.0 0.5; 0.5 0.0],
        ε           = 0.5,
    )
    @test calibrated.spec.ε === 0.5            # the constructor stores a literal verbatim
    @test isempty(effective_env_slice(calibrated))

    swept = LogitChoiceStage(layout;
        axis = :a,
        cost_matrix = [0.0 0.5; 0.5 0.0],
        ε           = FromEnv(:ξ),
    )
    @test swept.spec.ε === FromEnv(:ξ)         # and a FromEnv verbatim too, unresolved
    @test :ξ in effective_env_slice(swept)
    # The named key is what the sweep resolves against: backward! at that env runs finite.
    @test all(isfinite, backward!(swept, Float64[0.0, 0.0], (ξ = 0.5,)))

    # A user closure reading `env.bonus` is a third case: `closure_deps` is not declared and
    # closures are not introspected, so a stage whose env reads flow exclusively through one
    # has an empty slice.
    closure_stage = ArgmaxStage(layout;
        axis = :a,
        reward = (; env) -> [after == 1 ? 0.0 : env.bonus for after in 1:2, before in 1:2],
    )
    @test isempty(effective_env_slice(closure_stage))
end

@testset "effective_env_slice sees a payload's captured sources" begin
    # SearchMatchingStage combines κ = χ/(A·θ) out of three sources in one `RuntimePayload`, so the
    # env keys their `FromEnv`s name arrive through the payload's closure captures.
    sm_layout = GriddedLayout(:x => Discrete([0.5, 1.0, 2.0]), :emp => Discrete([:unemp, :emp]))
    sm = SearchMatchingStage(sm_layout; separation = FromEnv(:sep), effort_cost_scale = 0.5,
                             matching_efficiency = 0.5, tightness = FromEnv(:theta))
    @test Set(effective_env_slice(sm)) == Set((:sep, :theta))
    @test validate_env(sm, (sep = 0.1, theta = 1.5)) === nothing

    # ExogenousExit's hazard payload captures its survival source.
    exit_layout = GriddedLayout(:x => Discrete([1, 2, 3]), :exiting => Discrete([0]))
    exo = ExogenousExit(exit_layout; survival = FromEnv(:s), bequest = 0.0)
    @test Set(effective_env_slice(exo)) == Set((:s,))
    @test validate_env(exo, (s = 0.9,)) === nothing

    # A package payload over a `FromEnv` capture, wrapped directly as a scalar source.
    sel   = FromEnv(:λ)
    scale = HouseholdStages.RuntimePayload(nt -> resolve(sel, get(nt, :env, nothing)), (), true)
    mix_layout = GriddedLayout(:x => Discrete([1.0, 2.0, 3.0]))
    mix = MixingStage(mix_layout; axis = :x,
                      K_A = [0.9 0.1 0.0; 0.1 0.8 0.1; 0.0 0.1 0.9],
                      K_B = [0.4 0.3 0.2; 0.4 0.4 0.4; 0.2 0.3 0.4],
                      cost_scale = scale)
    @test Set(effective_env_slice(mix)) == Set((:λ,))
    @test validate_env(mix, (λ = 0.5,)) === nothing

    # A tuple of markers answers the union over its elements.
    @test HouseholdStages.env_keys((FromEnv(:a), FromEnv(:b), 1.0)) === (:a, :b)
end
