using Test
using HouseholdStages

# Small Aiyagari-shaped chain reused across helpers tests.
function _aiyagari_chain(; N_w::Int = 20)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(0.0, 30.0, N_w; spacing = :log),
        :income => Discrete([0.6, 1.4]),
    )
    P_y = [0.7 0.3; 0.3 0.7]
    shock = MarkovStage(layout; axis = :income, transition_matrix = P_y)
    receipt = WealthChangeStage(layout;
        wealth_post = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income,
        axis = :wealth)
    savings = ConsumptionSavingsStage(layout;
        β = 0.96,
        utility = (; c, env) -> c < 0 ? -Inf : log(c),
        axis = :wealth)
    return moments_at_end(shock ∘ receipt ∘ savings; K_supplied = :wealth)
end

_aiy_prices(K::Real; α = 0.36, δ = 0.08, L = 1.0, A = 1.0) =
    (; r = α * A * (K / L)^(α - 1) - δ, w = (1 - α) * A * (K / L)^α)


@testset "solve_steady_state_given_env! — V/Λ in return are independent copies" begin
    hh  = _aiyagari_chain()
    env = (; _aiy_prices(5.0)...)
    res = solve_steady_state_given_env!(hh, env)

    # The returned arrays are not the chain's own endpoint buffers, so a later sweep cannot
    # rewrite a caller's steady state under it.
    @test res.V !== V_start_buffer(hh)
    @test res.Λ !== Λ_end_buffer(hh)

    V_before, Λ_before = copy(res.V), copy(res.Λ)
    V_start_buffer(hh) .= 0
    Λ_end_buffer(hh)   .= 0
    @test res.V == V_before
    @test res.Λ == Λ_before
end


@testset "solve_transition_given_env_path! — kernel re-seat works (per-period re-solve)" begin
    # Every period of a transition path forwards through its own kernel: the chain re-solves period
    # t's backward step before its forward, so the forward reads the kernel that step populated.

    hh  = _aiyagari_chain()
    env_ss = (; _aiy_prices(5.0)...)
    ss  = solve_steady_state_given_env!(hh, env_ss)

    # Two distinct envs; chain should not error.
    env_a = (; _aiy_prices(5.0)...)
    env_b = (; _aiy_prices(5.5)...)
    env_path = [env_a, env_b, env_a, env_b]
    tr = solve_transition_given_env_path!(hh, env_path; Λ_0 = ss.Λ, V_T = ss.V)
    @test isfinite(tr.moments_path[end].K_supplied)
end


@testset "make_env / env_schema — closures don't surface in static schema" begin
    # For closure-bound stages (WealthChange / ConsumptionSavings) the static schema is empty: env
    # keys are read inside user closures, which the package does not introspect, so `make_env` has
    # no required fields to enforce and a missing key surfaces as a `getproperty` failure at the
    # first `backward!`. The schema is a contract only for `FromEnv` fields and explicit
    # `static_env_deps` (`abstract.jl`, `effective_env_slice`).
    hh = _aiyagari_chain()
    schema = env_schema(hh)
    @test schema isa NamedTuple
    # Aiyagari has no env-resolved fields and no static_env_deps; schema is empty.
    @test isempty(schema)

    env = make_env(hh; r = 0.05, w = 1.2)
    @test env.r == 0.05
    @test env.w == 1.2
end

