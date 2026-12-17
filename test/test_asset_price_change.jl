using Test
using HouseholdStages

@testset "AssetPriceChangeStage — wealth_post closure matches hand-built recipe" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0, 4.0]),
        :h => Discrete([0.0, 1.0, 2.0]),
    )
    stage_sugar = AssetPriceChangeStage(layout; holdings_axis = :h)
    stage_hand  = WealthChangeStage(layout;
        wealth_post = (; wealth, h, env) -> wealth + (env.q - env.q_last) * h,
        axis = :wealth,
    )

    env = (; q = 1.10, q_last = 1.00)

    V_end = reshape(Float64.(1:15), (5, 3))
    V_s = copy(backward!(stage_sugar, V_end, env))
    V_h = copy(backward!(stage_hand,  V_end, env))
    @test all(isapprox.(V_s, V_h; atol = 1e-12))

    Λ_start = rand(5, 3); Λ_start ./= sum(Λ_start)
    Λ_s = copy(forward!(stage_sugar, Λ_start))
    Λ_h = copy(forward!(stage_hand,  Λ_start))
    @test all(isapprox.(Λ_s, Λ_h; atol = 1e-12))

    # The same recipe with every field renamed: the axes and both env keys are kwargs, and the
    # stage revalues on the axis it was told to.
    named = GriddedLayout(:b => GriddedContinuous([0.0, 1.0, 2.0, 3.0, 4.0]),
                          :k => Discrete([0.0, 1.0, 2.0]))
    named_sugar = AssetPriceChangeStage(named; holdings_axis = :k, wealth_axis = :b,
                                        q_field = :p_now, q_last_field = :p_prev)
    named_hand  = WealthChangeStage(named;
        wealth_post = (; b, k, env) -> b + (env.p_now - env.p_prev) * k,
        axis = :b,
    )
    @test named_sugar.spec.axis === :b
    named_env = (; p_now = 1.10, p_prev = 1.00)
    @test copy(backward!(named_sugar, V_end, named_env)) ≈
          copy(backward!(named_hand,  V_end, named_env))
end

@testset "AssetPriceChangeStage — single-asset case (holdings_axis == wealth_axis)" begin
    # The asset IS the wealth axis, so the stage declares `(:wealth, :wealth)`. Dep discovery
    # dedupes the repeated axis, and the closure reads the one key twice.
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0]), :z => Discrete([1.0, 2.0]))
    stage = AssetPriceChangeStage(layout; holdings_axis = :wealth, wealth_axis = :wealth)
    @test stage.spec.axis === :wealth
    env = (; q = 1.5, q_last = 1.0)
    V_end = reshape(Float64.(1:8), (4, 2))
    @test backward!(stage, V_end, env) isa AbstractArray   # builds + runs (revaluation 0.5·wealth)
end
