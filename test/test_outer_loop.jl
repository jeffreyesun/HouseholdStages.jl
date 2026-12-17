using Test
using HouseholdStages


# A tiny Aiyagari-shaped chain — 2 income states, 20-point wealth grid —
# small enough that VFI converges in tens of iterations and the
# steady-state inner solves are sub-second.

function _tiny_aiyagari_layout(; N_w::Int = 20)
    return GriddedLayout(
        :wealth => GriddedContinuous(0.0, 30.0, N_w; spacing = :log),
        :income => Discrete([0.6, 1.4]),
    )
end

function _tiny_aiyagari_household(layout::GriddedLayout;
                                  β::Float64 = 0.96, σ::Float64 = 1.5)
    P_y = [0.7 0.3; 0.3 0.7]
    income_shock = MarkovStage(layout; axis = :income, transition_matrix = P_y)
    income_receipt = WealthChangeStage(layout;
        wealth_post  = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income,
        axis         = :wealth,
    )
    u(c) = c < 0 ? -Inf : (σ == 1.0 ? log(c) : (c^(1 - σ)) / (1 - σ))
    savings = ConsumptionSavingsStage(layout;
        β               = β,
        utility         = (; c, env) -> u(c),
        axis            = :wealth,
    )
    return moments_at_end(income_shock ∘ income_receipt ∘ savings; K_supplied = :wealth)
end

function _tiny_aiyagari_prices(K::Real; α::Float64 = 0.36, δ::Float64 = 0.08, L::Float64 = 1.0, A::Real = 1.0)
    r = α * A * (K / L)^(α - 1) - δ
    w = (1 - α) * A * (K / L)^α
    return (; r, w)
end


@testset "solve_steady_state_given_env! — bundles V + Λ at one env" begin
    layout = _tiny_aiyagari_layout()
    hh = _tiny_aiyagari_household(layout)
    env = (; K = 5.0, _tiny_aiyagari_prices(5.0)...)

    res = solve_steady_state_given_env!(hh, env;
                                         vfi_tol = 1e-6, lambda_tol = 1e-6)
    @test all(k -> haskey(res, k), (:V, :Λ, :moments, :history, :iters))
    @test res.iters > 0
    @test res.history.vfi_iters > 1
    @test res.history.lambda_iters > 1
    @test isapprox(sum(res.Λ), 1.0; atol = 1e-8)
    @test all(res.Λ .>= -1e-12)            # a distribution, not merely unit mass
    # Bellman fixed-point check
    @test maximum(abs, backward!(hh, res.V, env) .- res.V) < 1e-5
    @test res.moments.K_supplied > 0.0

    # The two legs are entry points of their own, each reporting its own convergence. They run on a
    # second household so the counts are read cold, as the bundled call's are.
    legs = _tiny_aiyagari_household(layout)
    vfi  = solve_vfi_steady_state_given_env!(legs, env; tol = 1e-6, maxiter = 1000)
    @test vfi.converged && vfi.iters > 1
    lambda = solve_lambda_steady_state_given_env!(legs; tol = 1e-6, maxiter = 50_000)
    @test lambda.converged && isapprox(sum(lambda.Λ), 1.0; atol = 1e-8)
end


@testset "solve_steady_state_given_env! — warm starts, from the buffers and from the kwargs" begin
    layout = _tiny_aiyagari_layout()
    hh = _tiny_aiyagari_household(layout)
    env = (; K = 5.0, _tiny_aiyagari_prices(5.0)...)

    res1 = solve_steady_state_given_env!(hh, env;
                                          vfi_tol = 1e-6, lambda_tol = 1e-6)
    # A repeat call at the same env picks up the buffers the first left at the fixed point.
    res2 = solve_steady_state_given_env!(hh, env;
                                          vfi_tol = 1e-6, lambda_tol = 1e-6)
    @test res2.history.vfi_iters ≤ res1.history.vfi_iters

    # The same start stated explicitly: both legs converge in vastly fewer iterations.
    res3 = solve_steady_state_given_env!(hh, env;
                                          V_init = res1.V, Λ_init = res1.Λ,
                                          vfi_tol = 1e-6, lambda_tol = 1e-6)
    @test res3.history.vfi_iters < res1.history.vfi_iters
    @test res3.history.lambda_iters < res1.history.lambda_iters
end


# Every stage shape runs the outer loop #
#---------------------------------------#
# The fixture is the deterministic map `x ↦ 0.5x + r`, whose stationary point is `2r`: the end-side
# mean of `:x` is then `2r` and its permanent-shock gradient is exactly 2, so the leaf carries an
# analytic oracle. Its backward operator has no flow reward, so `V` reaches its fixed point only from
# a `V_init` away from it — seeded with the `:x` coordinate it falls to `2r` at rate ½, and the tens
# of VFI iterations that takes are what the leaf/chain history comparison reads.

_mover_layout() = GriddedLayout(:x => GriddedContinuous(0.0, 4.0, 25))

"""
A leaf that moves each cell to `0.5x + env.r`, carrying the end-side mean of `:x` as its one moment.
"""
function _mover(layout = _mover_layout())
    mover = DeterministicContinuousStage(layout; axis = :x, destination = (; x, env) -> 0.5x + env.r)
    return moments_at_end(mover; m = :x)
end

"The `V` the mover's backward iteration starts from — the `:x` coordinate, a whole grid away from the fixed point."
_mover_V_init(layout = _mover_layout()) = collect(axis_grid(layout, :x))

@testset "the outer loop runs on a leaf, which agrees with `leaf ∘ IdentityStage`" begin
    layout = _mover_layout()
    env    = (; r = 1.0)
    T      = 4
    with_id(leaf) = leaf ∘ IdentityStage(layout)
    solve(stage) = solve_steady_state_given_env!(stage, env; V_init = _mover_V_init(layout),
                                                 vfi_tol = 1e-12, lambda_tol = 1e-12)

    ss_leaf  = solve(_mover(layout))
    ss_chain = solve(with_id(_mover(layout)))
    @test ss_leaf.moments.m ≈ 2.0 atol = 1e-8
    @test ss_leaf.moments.m ≈ ss_chain.moments.m atol = 1e-12
    @test ss_leaf.Λ ≈ ss_chain.Λ atol = 1e-12
    @test ss_leaf.history.vfi_iters > 1          # the backward fixed point is iterated, not landed on
    @test ss_leaf.history == ss_chain.history

    # The two inner solves on their own, and the uniform Λ the leaf's own start layout shapes.
    leaf = _mover(layout)
    @test solve_vfi_steady_state_given_env!(leaf, env; V_init = _mover_V_init(layout), tol = 1e-12).converged
    @test solve_lambda_steady_state_given_env!(leaf; tol = 1e-12).converged
    Λ0 = HouseholdStages._default_Λ_init(leaf)
    @test typeof(Λ0) == typeof(V_start_buffer(leaf))
    @test sum(Λ0) ≈ 1.0

    # The three derivative services, against the analytic gradient and against the chain.
    grad(stage) = compute_steady_state_gradient(stage, env; inputs = (:r,), outputs = (:m,))[(:r, :m)]
    @test grad(_mover(layout)) ≈ 2.0 rtol = 1e-4
    @test grad(_mover(layout)) ≈ grad(with_id(_mover(layout))) rtol = 1e-6

    fake_news(stage) = compute_fake_news_ssj(stage, env, T; inputs = (:r,), outputs = (:m,))
    @test size(fake_news(_mover(layout))) == (T, T)
    @test fake_news(_mover(layout)) ≈ fake_news(with_id(_mover(layout))) rtol = 1e-6

    direct(stage) = compute_direct_ssj(stage, fill(env, T); input = :r, s = 2, Λ_0 = ss_leaf.Λ, V_T = ss_leaf.V).m
    @test length(direct(_mover(layout))) == T
    @test direct(_mover(layout)) ≈ direct(with_id(_mover(layout))) rtol = 1e-6

    # The transition driver over a T-step env path: one more (V, Λ) than steps, one moment per step.
    path = solve_transition_given_env_path!(_mover(layout), fill(env, T);
                                            Λ_0 = ss_leaf.Λ, V_T = ss_leaf.V)
    @test length(path.V_path) == T + 1
    @test length(path.Λ_path) == T + 1
    @test length(path.moments_path) == T
    @test all(m -> m.m ≈ ss_leaf.moments.m, path.moments_path)   # a constant path holds the steady state
end


@testset "the outer loop runs on a product of leaves" begin
    layout = GriddedLayout(:x => GriddedContinuous(0.0, 4.0, 25), :g => Discrete([1]))
    env    = (; r = 1.0)

    ss = solve_steady_state_given_env!(product(_mover(layout), _mover(layout); axis = :g), env;
                                       vfi_tol = 1e-12, lambda_tol = 1e-12)
    @test sum(ss.Λ) ≈ 1.0 atol = 1e-10
    @test ss.moments.m ≈ 2.0 atol = 1e-8             # both factors' mass at `2r`, summed (R9)
end


# A block must close #
#--------------------#
# Individual stages regrid freely; the fixed-point solvers feed a block's own output back into its
# input, so the BLOCK's two ends have to agree. Layout equality, not size equality — a same-size
# crosswalk is equally ill-posed and the sup-norm would never notice.

@testset "the fixed-point solvers refuse a block that does not close" begin
    l4  = GriddedLayout(:x => GriddedContinuous([0.0, 1.0, 2.0, 3.0]))
    l2  = GriddedLayout(:x => GriddedContinuous([0.5, 2.5]))
    l4′ = GriddedLayout(:x => GriddedContinuous([0.2, 1.1, 2.2, 3.3]))

    shrinking = MarkovStage(l4, l2; axis = :x, transition_matrix = fill(0.25, 2, 4)) ∘ IdentityStage(l2)
    @test_throws "must be the same layout" solve_vfi_steady_state_given_env!(shrinking, nothing)
    @test_throws "must be the same layout" solve_lambda_steady_state_given_env!(shrinking)

    # The guard reads the stage's own two layouts, so a bare regridding leaf is refused alike.
    bare = MarkovStage(l4, l2; axis = :x, transition_matrix = fill(0.25, 2, 4))
    @test_throws "must be the same layout" solve_vfi_steady_state_given_env!(bare, nothing)
    @test_throws "must be the same layout" solve_lambda_steady_state_given_env!(bare)

    # Same size at both ends, different coordinates: a shape check would pass this.
    crossing = DeterministicContinuousStage(l4, l4′; axis = :x,
                                            destination = (; x) -> 0.5x + 0.3) ∘ IdentityStage(l4′)
    @test_throws "must be the same layout" solve_vfi_steady_state_given_env!(crossing, nothing)
    @test_throws "must be the same layout" solve_transition_given_env_path!(
        crossing, [nothing]; Λ_0 = zeros(4), V_T = zeros(4))

    # The square block it is built from still solves.
    square = MarkovStage(l4; axis = :x, transition_matrix = fill(0.25, 4, 4)) ∘ IdentityStage(l4)
    @test solve_vfi_steady_state_given_env!(square, nothing).converged
end


# The shared loop and its convergence metrics #
#---------------------------------------------#

@testset "the maxiter cap errors on the very step that converges" begin
    layout = _tiny_aiyagari_layout()
    hh  = _tiny_aiyagari_household(layout)
    env = (; K = 5.0, _tiny_aiyagari_prices(5.0)...)
    cold() = zero(V_start_buffer(hh))

    n = solve_vfi_steady_state_given_env!(hh, env; V_init = cold(), tol = 1e-6).iters
    # The cap is tested after the increment and without reading the freshly computed `diff`, so a
    # run that converges ON the maxiter-th step still errors; `n + 1` is the smallest cap it passes.
    @test_throws "failed to converge in $n iterations" solve_vfi_steady_state_given_env!(
        hh, env; V_init = cold(), tol = 1e-6, maxiter = n)
    @test solve_vfi_steady_state_given_env!(hh, env; V_init = cold(), tol = 1e-6, maxiter = n + 1).iters == n
end

