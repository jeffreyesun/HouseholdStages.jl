using Test
using HouseholdStages
using ForwardDiff

const HSE = HouseholdStages

# An Aiyagari block whose three stages each carry moments: the income shock records the cross-section it
# receives and the income it hands on, the receipt the cash on hand it produces, and the savings
# stage the cash on hand it starts from, consumption through the cell it sits on, and the assets it
# leaves.
_aiy_layout(N_w::Int = 20) = GriddedLayout(
    :wealth => GriddedContinuous(0.0, 30.0, N_w; spacing = :log),
    :income => Discrete([0.6, 1.4]),
)

function _moments_aiyagari(; N_w::Int = 20, β = 0.96)
    layout = _aiy_layout(N_w)
    shock   = with_moments(MarkovStage(layout; axis = :income, transition_matrix = [0.7 0.3; 0.3 0.7]);
                       A_lag = at_start(:wealth), Y = at_end(:income))
    receipt = moments_at_end(WealthChangeStage(layout;
                           wealth_post = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income,
                           axis = :wealth);
                       M = :wealth)
    saves = ConsumptionSavingsStage(layout; β, utility = (; c, env) -> c < 0 ? -Inf : log(c), axis = :wealth)
    saves = with_moments(saves;
                       M_start = at_start(:wealth),
                       C       = at_start((; wealth, cell) -> wealth - cell.destinations),
                       A       = at_end(:wealth))
    return shock ∘ receipt ∘ saves
end

_aiy_prices(K; α = 0.36, δ = 0.08) = (; r = α * K^(α - 1) - δ, w = (1 - α) * K^α)

_wealth_of(stage) = getproperty.(cell_array(end_layout(stage)), :wealth)


@testset "with_moments — consumption through the cell equals M − A and the budget identity" begin
    hh  = _moments_aiyagari()
    env = _aiy_prices(8.0)                                     # β(1+r) < 1, so no mass at the grid top
    res = solve_steady_state_given_env!(hh, env; lambda_tol = 1e-12)
    @test moment_names(hh) === (:A_lag, :Y, :M, :M_start, :C, :A)
    (; A_lag, Y, M, M_start, C, A) = res.moments

    # The start-side moment on the savings stage is the end-side moment on the receipt before it.
    @test M_start == M
    # Consumption two ways: cell by cell through the persisted destination, and as the aggregate
    # cash on hand minus the aggregate savings.
    @test C ≈ M - A atol = 1e-12
    @test keys(persisted(components(hh)[3])) === (:destinations,)    # the savings leaf
    # The aggregate budget identity: cash on hand is last period's assets at (1+r) plus labour income.
    @test M ≈ (1 + env.r) * A_lag + env.w * Y atol = 1e-10
    @test A_lag ≈ A atol = 1e-9                                # the same object at the two ends
    @test C > 0
end

@testset "with_moments — the chain-end moment pairs with the returned Λ exactly" begin
    hh  = _moments_aiyagari()
    env = _aiy_prices(8.0)
    res = solve_steady_state_given_env!(hh, env)
    @test res.moments.A ≈ sum(_wealth_of(hh) .* res.Λ) atol = 1e-14
    @test res.moments.A ≈ expectation(_wealth_of(hh), res.Λ) atol = 1e-14
end

@testset "with_moments — a Dual rebuild carries the cell's tangent into the moment" begin
    hh  = _moments_aiyagari()
    env = _aiy_prices(8.0)
    res = solve_steady_state_given_env!(hh, env; lambda_tol = 1e-10)

    C_ss = moments(hh).C

    hd  = lift_jacobian(hh; n_dual = 1)
    D   = eltype(V_start_buffer(hd))
    env_d = HSE._seed_env(env, (:r,), D)
    backward!(hd, D.(res.V), env_d)
    forward!(hd, D.(res.Λ))
    compute_moments!(hd, D.(res.Λ), env_d)
    (; C, M, A) = moments(hd)
    @test C isa D
    @test ForwardDiff.value(C) ≈ C_ss atol = 1e-9     # `res.Λ` is one sweep on from the iterate the solve paired
    @test ForwardDiff.partials(C, 1) != 0
    @test ForwardDiff.partials(C, 1) ≈ ForwardDiff.partials(M, 1) - ForwardDiff.partials(A, 1) atol = 1e-10

    # The same tangent is the direct method's contemporaneous entry: a date-1 shock read at date 1.
    path = [env, env, env]
    ∂C   = compute_direct_ssj(hh, path; input = :r, s = 1, Λ_0 = res.Λ, V_T = res.V)
    @test ∂C.C[1] ≈ ForwardDiff.partials(C, 1) atol = 1e-10
    @test length(∂C.C) == 3 && all(isfinite, ∂C.C)
end

@testset "with_moments — the adjoint identities hold after attaching one more moment at the top" begin
    hh  = _moments_aiyagari()
    env = _aiy_prices(8.0)
    res = solve_steady_state_given_env!(hh, env)
    top = moments_at_end(hh; mass = 1.0)
    backward!(top, res.V, env)
    Λ_start = rand(size(res.Λ)...)
    Λ_end   = copy(forward!(top, Λ_start))
    dΛ_end  = randn(size(res.Λ)...)
    @test sum(forward_adjoint!(top, dΛ_end) .* Λ_start) ≈ sum(dΛ_end .* Λ_end) atol = 1e-10
    # An equal chain, seated at the same point, is what the moment-carrying one is compared against.
    ref = _moments_aiyagari()
    backward!(ref, res.V, env)
    dV_start = randn(size(res.V)...)
    @test backward_adjoint!(top, dV_start) == backward_adjoint!(ref, dV_start)
end

@testset "with_moments — every driver accepts a chain with a moment attached after the fact" begin
    hh  = moments_at_end(_moments_aiyagari(); mass = 1.0)
    env = _aiy_prices(8.0)
    @test moment_names(hh) === (:A_lag, :Y, :M, :M_start, :C, :A, :mass)

    vfi = solve_vfi_steady_state_given_env!(hh, env; tol = 1e-6)
    @test vfi.converged
    lam = solve_lambda_steady_state_given_env!(hh; tol = 1e-6)
    @test lam.converged
    @test isnan(moments(hh).mass)               # the inner solvers evaluate nothing
    compute_moments!(hh, lam.Λ, env)
    @test moments(hh).mass ≈ 1.0 atol = 1e-8

    res = solve_steady_state_given_env!(hh, env)
    @test res.moments.mass ≈ 1.0 atol = 1e-8
    @test res.moments.A ≈ sum(_wealth_of(hh) .* res.Λ) atol = 1e-14

    tr = solve_transition_given_env_path!(hh, [env, _aiy_prices(8.5), env]; Λ_0 = res.Λ, V_T = res.V)
    @test length(tr.moments_path) == 3
    @test all(m -> keys(m) == moment_names(hh), tr.moments_path)
    @test all(t -> isapprox(tr.moments_path[t].A, sum(_wealth_of(hh) .* tr.Λ_path[t + 1]); atol = 1e-14), 1:3)

    g = compute_steady_state_gradient(hh, env; inputs = (:r,), outputs = (:C, :A))
    @test isfinite(g[(:r, :C)]) && isfinite(g[(:r, :A)])
    @test abs(g[(:r, :A)]) > 1.0                # the asset response to r, not a vacuous zero

    ∂ = compute_direct_ssj(hh, [env, env]; input = :w, s = 2, Λ_0 = res.Λ, V_T = res.V)
    @test keys(∂) == moment_names(hh) && all(isfinite, ∂.C) && ∂.C[2] != 0.0
end

@testset "with_moments — a `cell` moment is attached to the leaf that answers it, before composing" begin
    # A persisted array lives on one leaf, so the moment reading it is attached there and rides the
    # composition (R8); the chain itself persists nothing.
    coarse = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]))
    fine   = GriddedLayout(:wealth => GriddedContinuous([0.0, 0.5, 1.0, 1.5, 2.0]))
    regrid() = WealthChangeStage(coarse, fine; wealth_post = (; wealth) -> wealth, axis = :wealth)
    chooser() = ContinuousArgmaxStage(fine; reward = (; before, after) -> -0.5 * (after - 0.5 * before)^2, axis = :wealth)

    choose = with_moments(chooser(); C = at_start((; wealth, cell) -> wealth - cell.destinations))
    @test choose isa ContinuousArgmaxStage
    reg = regrid()
    w   = reg ∘ choose
    @test persisted(w) === (;)                                 # a chain persists nothing of its own

    backward!(w, zeros(5), NamedTuple())
    Λ_start = rand(3); Λ_start ./= sum(Λ_start)
    forward!(w, Λ_start)
    compute_moments!(w, Λ_start, NamedTuple())
    # The choice leaf's own destinations live on its own layout, and the moment pairs with the mass
    # the regrid hands it.
    pol = persisted(components(w)[2]).destinations
    @test size(pol) == (5,)
    wealth_fine = axis_grid(fine, :wealth)
    @test moments(w).C ≈ sum((wealth_fine .- Array(pol)) .* Λ_end_buffer(reg)) atol = 1e-12

    # `cell` is the one reserved keyword an integrand may name, so any other undeclared keyword is
    # refused by name wherever the entry lands.
    @test_throws "nor a reserved name (:cell,)" with_moments(regrid() ∘ chooser();
                                                             C = at_start((; policy) -> policy))

    # The savings leaf's consumption, read cell by cell and checked against cash on hand minus the
    # destination it persists.
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, 30.0, 20; spacing = :log), :income => Discrete([0.6, 1.4]))
    saves() = ConsumptionSavingsStage(layout; β = 0.96, utility = (; c, env) -> c < 0 ? -Inf : log(c), axis = :wealth)
    shock  = MarkovStage(layout; axis = :income, transition_matrix = [0.7 0.3; 0.3 0.7])
    ww     = moments_at_start(saves(); C = (; wealth, cell) -> wealth - cell.destinations) ∘ shock
    V_end  = [log(1 + wl) for wl in axis_grid(layout, :wealth), _ in 1:2]
    Λ      = fill(1 / 40, 20, 2)
    backward!(ww, V_end, NamedTuple())
    forward!(ww, Λ)
    compute_moments!(ww, Λ, NamedTuple())
    cash = reshape(collect(axis_grid(layout, :wealth)), :, 1)                     # (wealth, 1) over the layout
    @test moments(ww).C ≈
          sum((cash .- Array(persisted(first(components(ww))).destinations)) .* Λ) atol = 1e-14
end

@testset "with_moments — a chain's menu descends to the boundary it names, sharing no leaf" begin
    # R8: `at_end` to the last component, `at_start` to the first, recursing into a component that is
    # itself composite. F3: the rebuild is from spec throughout, so nothing is shared with the operand.
    layout = _aiy_layout()
    mk()   = MarkovStage(layout; axis = :income, transition_matrix = [0.7 0.3; 0.3 0.7])
    saves() = ConsumptionSavingsStage(layout; β = 0.96, utility = (; c, env) -> c < 0 ? -Inf : log(c), axis = :wealth)

    chain = mk() ∘ saves()                                     # 1 leaf, then a 2-leaf composite
    parts = components(chain)
    w     = with_moments(chain; A_lag = at_start(:wealth), A = at_end(:wealth))
    @test moment_names(components(w)[1]) === (:A_lag,)          # first component
    @test moment_names(components(w)[end]) === (:A,)            # last component
    @test all(c -> !any(x -> x === c, parts), components(w))    # F3: not one leaf in common

    # A component that is itself a product takes the whole entry into every factor.
    gl   = GriddedLayout(:z => Discrete([0.5, 1.5]), :group => Discrete([1]))
    gl2  = grow_axis(gl, :group, 2)
    zm() = MarkovStage(gl; axis = :z, transition_matrix = [0.5 0.5; 0.5 0.5])
    wp   = with_moments(IdentityStage(gl2) ∘ product(zm(), zm(); axis = :group); m = at_end(:z))
    @test moment_names(wp) === (:m,)                            # one name, one entry per factor
    @test all(f -> moment_names(f) === (:m,), components(components(wp)[2]))

    # A one-component chain is both boundaries at once.
    one = with_moments(ChainStage((mk(),)); A_lag = at_start(:wealth), A = at_end(:wealth))
    @test moment_names(one) === (:A_lag, :A)

    # An entry the boundary's leaf cannot evaluate is an error, never a silent move elsewhere.
    @test_throws "nor a reserved name (:cell,)" with_moments(mk() ∘ saves(); C = at_start(:consumption))
end

@testset "with_moments — a `cell` integrand that also reads env is filled at every `compute_moments!`" begin
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, 30.0, 20; spacing = :log), :income => Discrete([0.6, 1.4]))
    saves  = ConsumptionSavingsStage(layout; β = 0.96, utility = (; c, env) -> c < 0 ? -Inf : log(c), axis = :wealth)
    w      = with_moments(saves; C  = at_start((; wealth, cell) -> wealth - cell.destinations),
                                 rC = at_start((; wealth, cell, env) -> env.r * (wealth - cell.destinations)))
    V_end  = [log(1 + wl) for wl in axis_grid(layout, :wealth), _ in 1:2]
    Λ      = fill(1 / 40, 20, 2)
    sweep!(r) = (backward!(w, V_end, (; r)); forward!(w, Λ); compute_moments!(w, Λ, (; r)))
    sweep!(0.03)
    @test moments(w).rC ≈ 0.03 * moments(w).C atol = 1e-12
    sweep!(0.05)
    @test moments(w).rC ≈ 0.05 * moments(w).C atol = 1e-12

    # Under a Dual rebuild seeded in `r`, the moment's tangent is `C + r ∂C`: the env read and the
    # persisted destination's tangent both reach the integrand.
    D  = ForwardDiff.Dual{HSE.HhsLiftTag, Float64, 1}
    wd = with_eltype(w, D)
    env_d = HSE._seed_env((; r = 0.05), (:r,), D)
    backward!(wd, D.(V_end), env_d)
    forward!(wd, D.(Λ))
    compute_moments!(wd, D.(Λ), env_d)
    (; C, rC) = moments(wd)
    @test ForwardDiff.value(rC) ≈ 0.05 * ForwardDiff.value(C) atol = 1e-12
    @test ForwardDiff.partials(rC, 1) ≈ ForwardDiff.value(C) + 0.05 * ForwardDiff.partials(C, 1) atol = 1e-10
end
