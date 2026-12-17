using Test
using HouseholdStages

# The two θ-stage registry fixtures with no closed form are pinned by their constant outputs, one
# file for both: `stage_cases.jl` owns the builds, `theta_references.jl` the values.

include("stage_cases.jl")
include("theta_references.jl")

@testset "θ-stage registry fixtures hold their pinned values (1e-12)" begin
    cases = Dict(CASES)
    (stage, V_end, _, env) = cases["MeanPreservingSpreadStage"]()
    @test copy(backward!(stage, V_end, env)) ≈ THETA_REF_SPREAD.V atol = 1e-12
    @test persisted(stage).θstar ≈ THETA_REF_SPREAD.theta atol = 1e-12

    (stage, V_end, _, env) = cases["GaussianLoadingStage"]()
    @test copy(backward!(stage, V_end, env)) ≈ THETA_REF_LOADING.V atol = 1e-12
    @test persisted(stage).θstar ≈ THETA_REF_LOADING.theta atol = 1e-12
end
