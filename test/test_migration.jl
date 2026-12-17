using Test
using HouseholdStages
include("readers.jl")

# Small two-location layout used across the tests.
function _two_loc_layout(; n_w = 3, n_loc = 2)
    return GriddedLayout(
        :wealth => GriddedContinuous(collect(range(0.0, 1.0; length = n_w))),
        :location => Discrete(n_loc == 2 ? [:home, :abroad] :
                                          n_loc == 3 ? [:a, :b, :c] :
                                          [Symbol("loc$i") for i in 1:n_loc]),
    )
end

# `_mig_probs` is start-layout-shaped with the destination appended, so for these
# `(wealth, location)` layouts it indexes as `P[w, i, j] = P(w, i → j)`.


@testset "MigrationStage — cost matrix shape check (fires at construction)" begin
    layout = _two_loc_layout()
    # The two layouts give the cost's `(n_dest, n_origin)`; a literal matrix of another shape is
    # refused where it is written, not left to blow up inside the backward contraction.
    @test_throws DimensionMismatch MigrationStage(layout; axis = :location,
        migration_cost = [0.0 0.5 0.0; 0.5 0.0 0.0], ε = 1.0)
end

@testset "MigrationStage — env-dependent cost field via FromEnv (criterion #4)" begin
    # The migration cost C[destination, origin] is supplied by env (FromEnv(:C)),
    # so it re-materialises each backward and is part of the env contract (declared
    # in effective_env_slice) — not a side channel. Changing the
    # env cost changes the policy; the closed form matches at each env.
    layout = _two_loc_layout()
    stage = MigrationStage(layout; axis = :location,
                           migration_cost = FromEnv(:C), ε = 1.0)
    @test :C in effective_env_slice(stage)

    n_w, n_l = axissize.(layout.axes)
    V_end = zeros(n_w, n_l); V_end[:, 2] .= 0.5      # :abroad more valuable

    C_cheap = [0.0 0.1; 0.1 0.0]                     # easy to move
    C_dear  = [0.0 4.0; 4.0 0.0]                     # very costly to move

    V_cheap   = copy(backward!(stage, V_end, (C = C_cheap,)))
    eψC_cheap = copy(parent(stage.kernel.eψC))       # exp(−C_cheapᵀ/ε), seated by backward!
    prob_cheap = logit_probs(stage)
    V_dear  = copy(backward!(stage, V_end, (C = C_dear,)))
    eψC_dear = copy(parent(stage.kernel.eψC))
    prob_dear  = logit_probs(stage)

    # The stage carries no freshness cache, so the re-materialisation is observable directly:
    # a changed cost field rewrites eψC, and the same env rewrites it to the same thing.
    @test !(eψC_cheap ≈ eψC_dear)

    # Closed form holds at each env cost.
    for w_i in 1:n_w, i in 1:n_l
        @test V_cheap[w_i, i] ≈ log(sum(exp(-C_cheap[i, j] + V_end[w_i, j]) for j in 1:n_l)) atol = 1e-12
        @test V_dear[w_i, i]  ≈ log(sum(exp(-C_dear[i, j]  + V_end[w_i, j]) for j in 1:n_l)) atol = 1e-12
    end

    # The env-dependent cost genuinely changes the policy: from :home (origin 1),
    # the high cost suppresses the move to :abroad relative to the cheap case.
    @test prob_dear[1, 1, 2] < prob_cheap[1, 1, 2]
    @test !(V_cheap ≈ V_dear)

    # Mass conservation on forward, and re-solving at the same env is deterministic.
    Λ_start = fill(1.0 / (n_w * n_l), n_w, n_l)
    @test sum(forward!(stage, Λ_start)) ≈ 1.0 atol = 1e-12
    @test copy(backward!(stage, V_end, (C = C_dear,))) ≈ V_dear
    @test parent(stage.kernel.eψC) ≈ eψC_dear
end

@testset "MigrationStage — dep-varying cost: renters-only move (flexible cost feature)" begin
    # The cost varies along a tenure axis: owners pay +Inf to move (immobile),
    # renters pay Cbase. The cost is stored ONLY over (dest, origin, tenure) —
    # dep-only storage, never replicated over wealth.
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0]),
        :tenure => Discrete([:rent, :own]),
        :location => Discrete([:home, :abroad]),
    )
    Cbase = [0.0 0.4; 0.4 0.0]
    # C[dest, origin] over :location; varies along :tenure (owners immobile). The choice
    # axis is the matrix's two positional dims, so only :tenure is a kwarg.
    migcost(; tenure) = tenure == :own ? [0.0 Inf; Inf 0.0] : Cbase
    stage = MigrationStage(layout; axis = :location, migration_cost = migcost, ε = 1.0)
    n_w, n_t, n_l = axissize.(layout.axes)
    V_end = zeros(n_w, n_t, n_l); V_end[:, :, 2] .= 1.0      # :abroad more valuable
    backward!(stage, V_end, NamedTuple())

    # Dep-only storage: eψC's compact fiber array is (dest, origin, tenure), NOT over wealth.
    @test size(parent(stage.kernel.eψC)) == (n_l, n_l, n_t)

    # P[wealth, tenure, origin, dest]: the start layout (wealth, tenure, location) with the
    # destination appended.
    P = logit_probs(stage)
    @test size(P) == (n_w, n_t, n_l, n_l)

    # Owners (t = 2) never move; renters (t = 1) do move toward the better location.
    for w in 1:n_w, i in 1:n_l, j in 1:n_l
        i != j && @test P[w, 2, i, j] < 1e-12
    end
    @test P[1, 2, 1, 1] > 0.999                              # owner stays home
    @test P[1, 1, 1, 2] > 0.3                                # renter moves home → abroad

    # Mass conservation; closed-form (Gibbs no-leak) for the dep-varying cost.
    Λ0 = fill(1.0 / (n_w * n_t * n_l), n_w, n_t, n_l)
    @test sum(forward!(stage, Λ0)) ≈ 1.0 atol = 1e-12
    C(z, t, i, j) = (t == 2 && i != j) ? Inf : (i == j ? 0.0 : Cbase[i, j])
    for w in 1:n_w, t in 1:n_t, i in 1:n_l
        lse = log(sum(exp(-C(w, t, i, j) + V_end[w, t, j]) for j in 1:n_l))
        @test backward!(stage, V_end, NamedTuple())[w, t, i] ≈ lse atol = 1e-12
    end

    # The dep closure may read `env` alongside its dep: low-income households are immobile and
    # the rest pay a cost set by an env mobility scalar, which genuinely moves the policy.
    zl = GriddedLayout(:income => Discrete([0.6, 1.4]), :location => Discrete([:home, :abroad]))
    function env_migcost(; income, env)
        off = income < 1.0 ? Inf : 0.5 * env.mob
        return [0.0 off; off 0.0]
    end
    env_stage = MigrationStage(zl; axis = :location, migration_cost = env_migcost, ε = 0.9)
    V_z = randn(2, 2)
    @test !(copy(backward!(env_stage, V_z, (mob = 0.1,))) ≈
            copy(backward!(env_stage, V_z, (mob = 10.0,))))
    P_z = logit_probs(env_stage)
    @test all(P_z[1, i, j] < 1e-12 for i in 1:2, j in 1:2 if i != j)   # immobile at low income
end
