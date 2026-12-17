using Test
using HouseholdStages

@testset "HouseholdStages" begin

include("test_layout.jl")
include("test_closures.jl")
include("test_sources.jl")
include("test_scalar_field.jl")
include("test_stratified.jl")
include("test_kernel.jl")
include("test_transition_flexibility.jl")
include("test_markov_along.jl")
include("test_discrete_choice.jl")
include("test_migration.jl")
include("test_logit_utility.jl")
include("test_rational_inattention.jl")
include("test_buy_home.jl")
include("test_sell_home.jl")
include("test_argmax.jl")
include("test_continuous_argmax_stage.jl")
include("test_consumption_savings.jl")
include("test_refill_policy.jl")
include("test_deterministic_continuous.jl")
include("test_utility_stage.jl")
include("test_pointwise_scale.jl")
include("test_entry_reproduction.jl")
include("test_exit.jl")
include("test_mass_nonconservation.jl")
include("test_income.jl")
include("test_env_deps.jl")
include("test_env_usage_warning.jl")
include("test_moments.jl")
include("test_moments_attach.jl")
include("test_product.jl")
include("test_stage_accessors.jl")
include("test_nesting_matrix.jl")
include("test_mixing.jl")
include("test_search_matching.jl")
include("test_mean_preserving_spread.jl")
include("test_gaussian_loading.jl")
include("test_theta_references.jl")
include("test_streaming_choice_model.jl")
include("test_domain_wrappers.jl")
include("test_population.jl")
include("test_asset_price_change.jl")
include("test_borrowing_constraint.jl")
include("test_lift_jacobian.jl")
include("test_kernel_contract.jl")
include("test_stage_contract.jl")
include("test_eltype_contract.jl")
include("test_device_move.jl")
include("test_sequence_space.jl")
include("envelope_fake_news.jl")
include("test_outer_loop.jl")
include("test_simulate_paths.jl")
include("test_user_helpers.jl")

@testset "ForgetfulSumStage — resizes the forget axis to 1, at either end of the layout" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0]),
        :income => Discrete([0.5, 1.0, 1.5]),
        :taste => Discrete([:a, :b, :c, :d, :e]),
    )
    stage = ForgetfulSumStage(layout; axis = :taste)
    # Decision 7: the forget axis is RESIZED to a single level, not dropped — the
    # output keeps it at size 1 in the same tuple position.
    @test layout_size(end_layout(stage)) == (4, 3, 1)
    @test size(stage.scratch.V_start) == (4, 3, 5)
    @test size(stage.scratch.Λ_end)   == (4, 3, 1)

    V_end = reshape(Float64.(1:12), (4, 3, 1))
    V_start = backward!(stage, V_end, nothing)
    @test size(V_start) == (4, 3, 5)
    for t in 1:5
        @test V_start[:, :, t] == V_end[:, :, 1]
    end

    Λ_start = rand(Float64, 4, 3, 5); Λ_start ./= sum(Λ_start)
    Λ_end = forward!(stage, Λ_start)
    @test size(Λ_end) == (4, 3, 1)
    @test isapprox(sum(Λ_end), 1.0; atol = 1e-12)
    expected = sum(Λ_start; dims = 3)
    @test all(isapprox.(Λ_end, expected; atol = 1e-14))

    # The same three properties with the forget axis in the MIDDLE of a 4D layout: it is resized
    # in place, at position 3, and the two sweeps read and write through that position.
    mid = GriddedLayout(
        :w => GriddedContinuous([0.0, 1.0, 2.0]),
        :z => Discrete([0.5, 1.0, 1.5, 2.0]),
        :transient => Discrete([:lo, :hi]),
        :loc => Discrete([:A, :B, :C, :D, :E]),
    )
    mid_stage = ForgetfulSumStage(mid; axis = :transient)
    @test layout_size(end_layout(mid_stage)) == (3, 4, 1, 5)

    V_mid_end   = randn(3, 4, 1, 5)
    V_mid_start = backward!(mid_stage, V_mid_end, nothing)
    for w in 1:3, z in 1:4, t in 1:2, loc in 1:5
        @test V_mid_start[w, z, t, loc] == V_mid_end[w, z, 1, loc]
    end

    Λ_mid_start = rand(3, 4, 2, 5); Λ_mid_start ./= sum(Λ_mid_start)
    Λ_mid_end   = forward!(mid_stage, Λ_mid_start)
    @test isapprox(sum(Λ_mid_end), sum(Λ_mid_start); atol = 1e-12)
    @test all(isapprox.(Λ_mid_end, sum(Λ_mid_start; dims = 3); atol = 1e-14))
end

# R5 and R6 — the two bracketings of a three-operand expression are the same stage. Each bracketing
# is built from its own fresh operands, and the three legs differ from one another, so a bracketing
# the result remembered would show up in a sweep or a moment. The comparison is bit-for-bit: the
# operands are equal objects, and both bracketings must run the same components in the same order.

"""
Both sweeps and every moment of `stage`, seated and paired at `env`, as one comparable value.
"""
function sweeps_and_moments(stage, V_end, Λ_start, env)
    V = copy(backward!(stage, copy(V_end), env))
    Λ = copy(forward!(stage, copy(Λ_start)))
    compute_moments!(stage, copy(Λ_start), env)
    return (V, Λ, moments(stage))
end

@testset "∘ and ⊕ — both bracketings of a three-operand expression are one stage" begin
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]), :group => Discrete([1]))
    # Three legs that differ, so the order and the grouping of the components are both observable.
    leg(name, p, q) = with_moments(MarkovStage(layout; axis = :z, transition_matrix = [1-p q; p 1-q]);
                                   (name => at_end(:z),)...)
    a() = leg(:m1, 0.1, 0.2)
    b() = leg(:m2, 0.3, 0.4)
    c() = leg(:m3, 0.5, 0.6)

    V_end   = reshape([0.3, 0.8], 2, 1)
    Λ_start = reshape([0.25, 0.75], 2, 1)
    env     = NamedTuple()
    @test length(components((a() ∘ b()) ∘ c())) == 3
    @test sweeps_and_moments((a() ∘ b()) ∘ c(), V_end, Λ_start, env) ==
          sweeps_and_moments(a() ∘ (b() ∘ c()), V_end, Λ_start, env)

    # `⊕` splices a product operand, so its two bracketings and the n-ary form are one stage too.
    V3 = [0.3 0.5 0.9; 0.8 0.2 0.4]
    Λ3 = [0.10 0.20 0.20; 0.15 0.25 0.10]
    @test length(components((a() ⊕ b()) ⊕ c())) == 3
    @test sweeps_and_moments((a() ⊕ b()) ⊕ c(), V3, Λ3, env) ==
          sweeps_and_moments(a() ⊕ (b() ⊕ c()), V3, Λ3, env) ==
          sweeps_and_moments(product(a(), b(), c(); axis = :group), V3, Λ3, env)
end

end
