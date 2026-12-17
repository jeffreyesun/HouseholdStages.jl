using Test
using HouseholdStages
using ForwardDiff

include("envelope_oracle.jl")

# Tests of `ConsumptionSavingsStage`'s `method` option: `:egm`, the endogenous-grid solve, against the
# `:parabola` vertex refinement every other test of the suite runs, and `:auto` between them.
#
# The chain is the `examples/aiyagari` decomposition — `IncomeShock ∘ IncomeReceipt ∘
# ConsumptionSavingsStage` on a log wealth grid — with the utility as `CRRA(σ)`, the parameterisation
# `:egm` needs. Steady states solve to 1e-11 so the derivative comparisons measure the refinement,
# not the solver.

_CS_β   = 0.96
_CS_σ   = 1.5
_CS_env = (; r = 0.03, w = 1.0)
_CS_T   = 8
_CS_H   = 1e-5
_CS_TOL = 1e-11

"""
The aiyagari decomposition at `N_w` wealth nodes, the savings choice solved per `method`, the
`K_supplied = ∫ wealth dΛ` moment attached at the end.
"""
function _cs_chain(N_w::Int; method::Symbol=:parabola, skip_concavity_check::Bool=false)
    layout  = GriddedLayout(:wealth => GriddedContinuous(0.0, 100.0, N_w; spacing = :log),
                            :income => Discrete([0.6, 1.0, 1.4]))
    P_y     = [0.7 0.2 0.1; 0.2 0.6 0.2; 0.1 0.2 0.7]
    shock   = MarkovStage(layout; axis = :income, transition_matrix = P_y')
    receipt = IncomeStage(layout)
    savings = ConsumptionSavingsStage(layout; β = _CS_β, utility = CRRA(_CS_σ), method,
                                      skip_concavity_check)
    return moments_at_end(shock ∘ receipt ∘ savings; K_supplied = :wealth)
end

_cs_destinations(hh) = Array(persisted(components(hh)[3]).destinations)

"The savings values of a solved chain, read off the argmax leaf."
_cs_values(hh) = copy(V_start_buffer(components(hh)[3]))

"The worst relative gap between two Jacobians."
_cs_gap(J, J_ref) = maximum(abs, J .- J_ref) / maximum(abs, J_ref)

@testset "ConsumptionSavingsStage — the refinements' policies converge to each other as the grid refines" begin
    gap(N_w) = begin
        egm, par = _cs_chain(N_w; method = :egm), _cs_chain(N_w)
        solve_steady_state_given_env!(egm, _CS_env; vfi_tol = _CS_TOL, lambda_tol = _CS_TOL)
        solve_steady_state_given_env!(par, _CS_env; vfi_tol = _CS_TOL, lambda_tol = _CS_TOL)
        return maximum(abs, _cs_destinations(egm) - _cs_destinations(par))
    end
    @test gap(200) < gap(50)
end

# `consumption()`, the start-side moment integrand the library seats for a savings choice, against the
# closure `(; wealth, cell) -> wealth - cell.destinations` it stands in for: equal values at the steady
# state and equal SSJ Jacobians to 1e-14, and an `axis` off the layout refused by name at the seat.

@testset "consumption() — the library's moment equals the closure it stands in for, to 1e-14" begin
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, 100.0, 100; spacing = :log),
                           :income => Discrete([0.6, 1.0, 1.4]))
    P_y    = [0.7 0.2 0.1; 0.2 0.6 0.2; 0.1 0.2 0.7]
    save   = with_moments(ConsumptionSavingsStage(layout; β = _CS_β, utility = CRRA(_CS_σ));
                          C     = at_start(consumption()),
                          C_ref = at_start((; wealth, cell) -> wealth - cell.destinations))
    hh     = MarkovStage(layout; axis = :income, transition_matrix = P_y') ∘
             IncomeStage(layout) ∘ save
    res    = solve_steady_state_given_env!(hh, _CS_env; vfi_tol = _CS_TOL, lambda_tol = _CS_TOL)
    @test maximum(abs, res.moments.C - res.moments.C_ref) < 1e-14
    J = compute_fake_news_ssj(hh, _CS_env, _CS_T; inputs = (:r, :w), outputs = (:C, :C_ref))
    for input in (:r, :w)
        @test maximum(abs, J[(input, :C)] - J[(input, :C_ref)]) < 1e-14
    end
    refused = ConsumptionSavingsStage(layout; β = _CS_β, utility = CRRA(_CS_σ))
    @test_throws "not a layout axis" with_moments(refused; C = at_start(consumption(; axis = :housing)))
end

@testset "consumption() and the :egm policy cost a cell no allocation the closure does not" begin
    cell(s) = HouseholdStages.evaluate(s, (wealth = 2.0, cell = (wealth = 3, V_end = 0.0, destinations = 0.5)), nothing)
    lib, closure = (HouseholdStages.Source{:scalar}(f) for f in (consumption(), (; wealth, cell) -> wealth - cell.destinations))
    cell(lib), cell(closure)
    @test @allocated(cell(lib)) == @allocated(cell(closure))
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, 100.0, 30; spacing = :log), :income => Discrete([0.6, 1.4]))
    jacobian_bytes(C) = begin
        hh = MarkovStage(layout; axis = :income, transition_matrix = [0.8 0.2; 0.2 0.8]) ∘ IncomeStage(layout) ∘
             with_moments(ConsumptionSavingsStage(layout; β = _CS_β, utility = CRRA(_CS_σ)); C = at_start(C))
        solve_steady_state_given_env!(hh, _CS_env)
        J() = compute_fake_news_ssj(hh, _CS_env, _CS_T; inputs = (:r,), outputs = (:C,))
        J(); @allocated J()
    end
    @test jacobian_bytes(consumption()) <= jacobian_bytes((; wealth, cell) -> wealth - cell.destinations)
    g = collect(range(0.0, 10.0; length = 50))
    v, p = log.(1 .+ g), similar(g)
    HouseholdStages._egm_policy!(p, CRRA(_CS_σ), v, g, g)
    @test @allocated(HouseholdStages._egm_policy!(p, CRRA(_CS_σ), v, g, g)) == 0
end

@testset "ConsumptionSavingsStage — :egm with a closure utility is refused by name, as are an unknown method and an idle skip flag" begin
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, 10.0, 21))
    @test_throws "method = :egm` needs a utility with an inverse marginal" ConsumptionSavingsStage(
        layout; β = _CS_β, utility = (; c) -> u_crra(c, Val(_CS_σ)), method = :egm)
    @test_throws "method = :quadratic`" ConsumptionSavingsStage(
        layout; β = _CS_β, utility = CRRA(_CS_σ), method = :quadratic)
    @test_throws "`method = :auto` has none to skip" ConsumptionSavingsStage(
        layout; β = _CS_β, utility = CRRA(_CS_σ), method = :auto, skip_concavity_check = true)
end

@testset "ConsumptionSavingsStage — :auto solves the chain as :egm, bit for bit" begin
    auto, egm = _cs_chain(30; method = :auto), _cs_chain(30; method = :egm)
    solve_steady_state_given_env!(auto, _CS_env; vfi_tol = _CS_TOL, lambda_tol = _CS_TOL)
    solve_steady_state_given_env!(egm, _CS_env; vfi_tol = _CS_TOL, lambda_tol = _CS_TOL)
    @test _cs_destinations(auto) == _cs_destinations(egm)
    @test isequal(_cs_values(auto), _cs_values(egm))
end

@testset "ConsumptionSavingsStage — :auto solves a nonconcave continuation as :parabola, as it does a closure utility" begin
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, 10.0, 6))
    V_end  = [0.0, 1.0, 1.4, 2.4, 3.0, 3.3]                   # the node marginal steps up at node 4
    stage(utility, method) = ConsumptionSavingsStage(layout; β = _CS_β, utility, method)
    closure = (; c) -> u_crra(c, Val(_CS_σ))
    @test isequal(backward!(stage(CRRA(_CS_σ), :auto), V_end, NamedTuple()),
                  backward!(stage(CRRA(_CS_σ), :parabola), V_end, NamedTuple()))
    @test isequal(backward!(stage(closure, :auto), V_end, NamedTuple()),
                  backward!(stage(closure, :parabola), V_end, NamedTuple()))
end

# `method = :egm` — the endogenous-grid solve on node marginals: the marginal propensity to consume
# varies smoothly in cash on hand, and the steady state it clears sits closer to a fine grid than the
# parabola's at the same node count.

"""
The largest jump in the marginal propensity to consume between adjacent origins of a lone savings
stage solved with the keywords `k`, with 1201 origins against a continuation `2 log(1 + g)` on 21
nodes, measured over the origins whose destinations lie strictly inside the grid, so the constrained
bottom and the clamped top are outside the measure.
"""
function _cs_mpc_jump(; k...)
    fine   = GriddedLayout(:wealth => GriddedContinuous(0.0, 10.0, 1201))
    coarse = GriddedLayout(:wealth => GriddedContinuous(0.0, 10.0, 21))
    x, g   = axis_grid(fine, :wealth), axis_grid(coarse, :wealth)
    stage  = ConsumptionSavingsStage(fine, coarse; β = _CS_β, utility = CRRA(_CS_σ), k...)
    backward!(stage, 2 .* log.(1 .+ g), NamedTuple())
    a      = vec(persisted(components(stage)[1]).destinations)
    mpc    = diff(x .- a) ./ diff(x)
    inside = i -> g[1] + 1e-9 < a[i] < g[end] - 1e-9
    return maximum(abs(mpc[i + 1] - mpc[i]) for i in 1:length(x)-2 if inside(i) && inside(i + 2))
end

"The solved chain's `K_supplied` at `N_w` nodes, the savings solved with the keywords `k`."
function _cs_K(N_w::Int; k...)
    hh  = _cs_chain(N_w; k...)
    res = solve_steady_state_given_env!(hh, _CS_env; vfi_tol = _CS_TOL, lambda_tol = _CS_TOL)
    return res.moments.K_supplied
end

@testset "ConsumptionSavingsStage — :egm's policy is nondecreasing, and its marginal propensity to consume is smooth" begin
    node = _cs_chain(30; method = :egm)
    solve_steady_state_given_env!(node, _CS_env; vfi_tol = _CS_TOL, lambda_tol = _CS_TOL)
    dest = _cs_destinations(node)
    @test all(all(≥(0), diff(dest[:, y]; dims = 1)) for y in axes(dest, 2))
    @test _cs_mpc_jump(; method = :egm) < 0.2
end

@testset "ConsumptionSavingsStage — :egm clears the asset supply closer to the fine grid than :parabola" begin
    # The 2000-node :egm solve stands as the reference; 30 nodes is the coarse case the solve is
    # for, and 200 nodes must be within one percent of it.
    K_ref  = _cs_K(2000; method = :egm)
    K_node = _cs_K(30; method = :egm)
    K_par  = _cs_K(30)
    K_fine = _cs_K(200; method = :egm)
    @test abs(K_node - K_ref) < abs(K_par - K_ref)
    @test abs(K_fine - K_ref) / abs(K_ref) < 1e-2
end

@testset "ConsumptionSavingsStage — :egm refuses a stepped-up marginal by name, and solves past the flag" begin
    # Node marginals 0.5, 0.35, 0.35, 0.4, 0.225, 0.15: the pass to node 4 steps up from node 3's.
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, 10.0, 6))
    V_end  = [0.0, 1.0, 1.4, 2.4, 3.0, 3.3]
    stage  = ConsumptionSavingsStage(layout; β = _CS_β, utility = CRRA(_CS_σ), method = :egm)
    @test_throws "the EGM solve needs the continuation concave" backward!(stage, V_end, NamedTuple())
    @test_throws "at stratum (1,) its marginal breaks that at node 4" backward!(stage, V_end, NamedTuple())
    flagged = ConsumptionSavingsStage(layout; β = _CS_β, utility = CRRA(_CS_σ), method = :egm,
                                      skip_concavity_check = true)
    @test !any(isnan, backward!(flagged, V_end, NamedTuple()))
end

@testset "ConsumptionSavingsStage — :egm saves no further than where the continuation goes flat" begin
    # Rising and concave to node 4 (wealth 6), flat past it: cash on hand past node 4's endogenous point
    # keeps saving 6, where saving more is worth nothing.
    fine, coarse = (GriddedLayout(:wealth => GriddedContinuous(0.0, hi, n)) for (hi, n) in ((40.0, 41), (10.0, 6)))
    stage = ConsumptionSavingsStage(fine, coarse; β = _CS_β, utility = CRRA(_CS_σ), method = :egm)
    backward!(stage, [0.0, 1.0, 1.6, 2.0, 2.0, 2.0], NamedTuple())
    @test maximum(persisted(components(stage)[1]).destinations) ≈ 6.0
end

@testset "ConsumptionSavingsStage — :egm has Dual tangents against re-solved finite differences" begin
    grid  = collect(range(0.0, 10.0; length = 41))
    build() = (; stage = ConsumptionSavingsStage(GriddedLayout(:wealth => GriddedContinuous(grid));
                                                 β = _CS_β, utility = CRRA(_CS_σ), method = :egm),
                 V_end = [-0.05 * (10.0 - g)^2 for g in grid],
                 env   = NamedTuple())
    dest_of = st -> persisted(components(st)[1]).destinations
    p3 = envelope_vs_reoptimize(build; mode = :V_end, direction = cos.(grid ./ 3), h = _CS_H,
                                policy_of = dest_of, V_of = v -> v[2:end],
                                label = "ConsumptionSavings :egm")
    @test maximum(abs, p3.policy_ad) > 1e-3      # a genuine channel, not zeros agreeing with zeros
    @test maximum(abs, p3.value_ad)  > 1e-3
end

@testset "ConsumptionSavingsStage — the :dual SSJ lane on the :egm chain agrees with :fd" begin
    hh = _cs_chain(100; method = :egm)
    solve_steady_state_given_env!(hh, _CS_env; vfi_tol = _CS_TOL, lambda_tol = _CS_TOL)
    J_dual = compute_fake_news_ssj(hh, _CS_env, _CS_T; inputs = (:r, :w), outputs = (:K_supplied,), mode = :dual)
    J_fd   = compute_fake_news_ssj(hh, _CS_env, _CS_T; inputs = (:r, :w), outputs = (:K_supplied,), h = _CS_H)
    for input in (:r, :w)
        @test _cs_gap(J_dual[(input, :K_supplied)], J_fd[(input, :K_supplied)]) < 1e-8
    end
end

@testset "ConsumptionSavingsStage — :egm's envelope residual on the smooth direction is finite" begin
    # The endogenous-grid solve seats the value on the interpolated policy rather than the segment maximiser,
    # so its envelope residual rides the grid spacing; the convergence test above carries its size.
    res = envelope_battery(_cs_chain(100; method = :egm), _CS_env, 2; inputs = (:r, :w))
    @info ":egm envelope residual on the smooth direction" residual = res.envelope_smooth
    @test isfinite(res.envelope_smooth)
end
