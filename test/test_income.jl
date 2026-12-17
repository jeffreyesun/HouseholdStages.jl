using Test
using HouseholdStages

# IncomeStage is a domain wrapper over WealthChangeStage with the standard cash-on-hand
# receipt `(1+r)·wealth + w·income`. These check the default matches a hand-built
# WealthChangeStage and that the `axis` override + custom `wealth_post` both work.

@testset "IncomeStage — default and overridden receipts equal the hand-built WealthChange" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0, 4.0]),
        :income => Discrete([0.6, 1.0, 1.4]),
    )
    env = (; r = 0.04, w = 1.1)

    inc = IncomeStage(layout)
    wc  = WealthChangeStage(layout;
            wealth_post = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income)

    @test inc isa DeterministicContinuousStage   # WealthChange (hence Income) returns the primitive

    V_end = reshape(Float64.(1:15), (5, 3))
    @test backward!(inc, V_end, env) == backward!(wc, V_end, env)

    Λ = rand(5, 3); Λ ./= sum(Λ)
    @test forward!(inc, copy(Λ)) == forward!(wc, copy(Λ))

    # The same equivalence with both overrides in play: a custom `wealth_post` (a pure-return
    # receipt, no labour income) on a differently-named wealth axis.
    alt_layout = GriddedLayout(
        :assets => GriddedContinuous([0.0, 1.0, 2.0, 3.0]),
        :income => Discrete([1.0, 2.0]),
    )
    alt_env = (; r = 0.02, w = 1.0)
    alt_inc = IncomeStage(alt_layout; axis = :assets,
                          wealth_post = (; assets, env) -> (1 + env.r) * assets)
    alt_wc  = WealthChangeStage(alt_layout; axis = :assets,
                          wealth_post = (; assets, env) -> (1 + env.r) * assets)
    V_alt = reshape(Float64.(1:8), (4, 2))
    @test backward!(alt_inc, V_alt, alt_env) == backward!(alt_wc, V_alt, alt_env)
end

@testset "IncomeStage — non-:income shock axis via income_axis" begin
    # Regression: the default wealth_post hard-coded the kwarg `income`; `income_axis` generalises it
    # so a shock axis named anything (`:employment`, …) works with the default budget.
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0]),
                           :employment => Discrete([0.0, 1.0]))
    env = (; r = 0.02, w = 1.0)
    inc = IncomeStage(layout; income_axis = :employment)
    wc  = WealthChangeStage(layout; axis = :wealth,
                            wealth_post = (; wealth, employment, env) -> (1 + env.r) * wealth + env.w * employment)
    V_end = reshape(Float64.(1:8), (4, 2))
    @test backward!(inc, V_end, env) == backward!(wc, V_end, env)
end
