using Test
using HouseholdStages
using HouseholdStages: _perturb, _fake_news_YD, _fake_news_matrices, seed_pullback, _seed_env,
    FakeNewsTag, V_start_buffer, Λ_end_buffer, _default_fd_step, _step_at_precision
using ForwardDiff: Dual, value, partials, tagtype
using LinearAlgebra: norm
using Logging: with_logger

# Driver fixtures and the direct-method oracle #
#----------------------------------------------#
# The oracle the driver is measured against is the zero-AD baseline of `SSJ_DERIVATIVES.md` §3.2:
# perturb one date of an `env` path, re-solve the transition (which re-optimizes, so no channel is
# frozen), difference the moment paths. Both it and the driver are `O(h²)` objects, so the fixtures
# solve their steady states to `1e-11`. At the package defaults (`vfi_tol = 1e-7`,
# `lambda_tol = 1e-6`) the two agree only to 2.2e-5 relative, and that residual is not the driver:
# it is `lambda_tol` alone — the distance from `Λ_ss` to the true stationary distribution, which
# the two methods propagate differently. Tightening `vfi_tol` to 1e-11 at the default
# `lambda_tol` leaves it at 2.2e-5; tightening `lambda_tol` to 1e-11 collapses it to 2.0e-10.

_SSJ_H   = 1e-5      # FD step: flat over 1e-4…1e-6, where the `O(h²)`/roundoff trade sits
_SSJ_TOL = 1e-11     # steady-state solve tolerance for both inner fixed points

# One evaluation of either of `_ssj_stages`' two user closures, which is one cell of a fill of the
# field that closure feeds. A file-level `const` rather than a capture, so both closures stay isbits
# and fill where their buffers live.
const SSJ_FILLS = Ref(0)

"The three stages of the Aiyagari chain of `test_lift_jacobian.jl`, on a wealth grid fine enough to hold an interior stationary distribution."
function _ssj_stages(; nw::Int = 30, wmax::Real = 12.0)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(0.0, wmax, nw),
        :income => Discrete([0.5, 1.5]),
    )
    shock   = MarkovStage(layout; axis = :income, transition_matrix = [0.7 0.3; 0.3 0.7])
    receipt = WealthChangeStage(layout;
        wealth_post = (; wealth, income, env) -> (SSJ_FILLS[] += 1; (1 + env.r) * wealth + env.w * income),
        axis        = :wealth,
    )
    saves = ConsumptionSavingsStage(layout; β = 0.96,
                                    utility = (; c) -> (SSJ_FILLS[] += 1; log(c)), axis = :wealth)
    return (; shock, receipt, saves)
end

"The Aiyagari chain with `moments` attached at its end."
function _ssj_aiyagari(; moments = (; K_supplied = at_end(:wealth)), kwargs...)
    (; shock, receipt, saves) = _ssj_stages(; kwargs...)
    return with_moments(shock ∘ receipt ∘ saves; moments...)
end

"One Aiyagari factor of the `⊕` fixtures: income persistence `P`, on a layout carrying `:group` at size 1."
function _ssj_factor(P)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(0.0, 6.0, 12),
        :income => Discrete([0.5, 1.5]),
        :group  => Discrete([1]),
    )
    return MarkovStage(layout; axis = :income, transition_matrix = P) ∘
           WealthChangeStage(layout;
               wealth_post = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income,
               axis        = :wealth) ∘
           ConsumptionSavingsStage(layout; β = 0.96, utility = (; c) -> log(c), axis = :wealth)
end

"""
An OLG-class `⊕` block: two Aiyagari factors differing in their income persistence, joined on
`:group`, carrying the whole-population `:wealth` moment. The product fans the moment into both
factors and reports their sum at the read, so `wealth` is the scalar aggregate over `:group`; its
two ends are the product's own, which are equal, so the steady-state fixed point takes it directly.
"""
_ssj_product() =
    moments_at_end(product(_ssj_factor([0.7 0.3; 0.3 0.7]), _ssj_factor([0.9 0.1; 0.1 0.9]); axis = :group);
                   wealth = :wealth)

"""
The direct method by finite differences on transition paths: column `s` perturbs `env_path[s]` by
`±h` and differences the moment paths, from `Λ_0 = Λ_ss` to `V_T = V_ss`.
"""
function _ssj_direct_J(hh, env_ss, V_ss, Λ_ss, T, input, output; h = _SSJ_H)
    lane(δ, s) = solve_transition_given_env_path!(hh,
                     [t == s ? _perturb(env_ss, input, δ) : env_ss for t in 1:T];
                     Λ_0 = Λ_ss, V_T = V_ss).moments_path
    return stack(map(1:T) do s
        m_plus, m_minus = lane(+h, s), lane(-h, s)
        [(m_plus[t][output] - m_minus[t][output]) / (2h) for t in 1:T]
    end)
end

"""
The driver's own `(𝒟, 𝒴)` for one input, read straight out of the lane machinery. Given the same
`(V_ss, Λ_ss)` the driver reads off the chain's buffers, this reproduces its lanes exactly.
"""
_ssj_YD(hh, env, V_ss, Λ_ss, T, input, output; h = _SSJ_H, mode::Symbol = :fd) =
    only(_fake_news_YD(hh, env, V_ss, Λ_ss, T, (input,), Val(mode); h, out_names = (output,)))

"Worst relative gap between two Jacobians, on the scale of the reference."
_ssj_gap(J, J_ref) = maximum(abs, J .- J_ref) / maximum(abs, J_ref)

"Worst gap on the anticipation block `t < s`."
_ssj_antic(J, J_ref, T) = maximum(abs, [J[t, s] - J_ref[t, s] for s in 2:T for t in 1:(s - 1)])

"The quadratic mixing cost at an env-carried curvature: `c(θ) = θ²/2κ`, argmax `clamp(κy, 0, 1)`."
_ssj_mix_cost(θ; env) = θ^2 / (2 * env.κ)

"""
An Aiyagari chain whose income transition is a CHOSEN mixture: the household pays `θ²/2κ` to raise
the probability that the persistent kernel operates rather than the mean-reverting one. The seated
`θ*` carries a tangent in both channels a driver drives — `:r` through `V_end`, `:κ` through the
cost's own env argument — and the forward routes mass by that same `θ*`.
"""
function _ssj_mixing(; nw::Int = 16)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(0.0, 8.0, nw),
        :income => Discrete([0.5, 1.5]),
    )
    mix = MixingStage(layout; axis = :income, K_A = [0.95 0.05; 0.05 0.95], K_B = [0.4 0.6; 0.6 0.4],
                      cost = _ssj_mix_cost)
    receipt = WealthChangeStage(layout;
        wealth_post = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income,
        axis        = :wealth,
    )
    saves = ConsumptionSavingsStage(layout; β = 0.96, utility = (; c) -> log(c), axis = :wealth)
    return moments_at_end(mix ∘ receipt ∘ saves; K_supplied = :wealth)
end

"The seated mixing weight of a wrapped chain whose leading component is the `MixingStage`."
_ssj_θ(hh) = persisted(first(components(hh))).θstar

@testset "J_from_F — recursive cumulation by hand" begin
    # F[s, t]: row 1 = direct effect at shock time t; row > 1 = effect s
    # periods after the shock. J cumulates anti-diagonals.
    F = Float64[
        1  2  3 ;       # direct effects at t = 1, 2, 3
        0  0  0 ;       # 1-period-ahead distribution-mediated effects
        0  0  0 ;       # 2-period-ahead
    ]
    # With no distribution-mediated effects the cumulation only carries the row-1 direct effects
    # down the anti-diagonals: J[s+1, t] += J[s, t-1].
    J = J_from_F(F)
    @test J[1, :] == [1, 2, 3]    # direct effects unchanged
    @test J[2, 1] == 0
    @test J[2, 2] == 1            # added from J[1, 1] = 1
    @test J[2, 3] == 2            # added from J[1, 2] = 2
    @test J[3, 1] == 0
    @test J[3, 2] == 0
    @test J[3, 3] == 1            # added from J[2, 2] = 1

    # The other face of the same recursion: one shock date with distribution-mediated effects in
    # every row. Row s is F[s] plus the previous row shifted along the anti-diagonal.
    F_mediated = Float64[
        1  0  0 ;
        2  0  0 ;
        3  0  0 ;
    ]
    J_mediated = J_from_F(F_mediated)
    @test J_mediated[1, :] == [1, 0, 0]
    @test J_mediated[2, :] == [2, 1, 0]
    @test J_mediated[3, :] == [3, 2, 1]
end

@testset "build_F — direct effects in row 1; outer products in rows ≥ 2" begin
    curlyY = Float64[1.0, 2.0]
    curlyD = [Float64[0.5, 0.5], Float64[1.0, 0.0]]  # one per shock time
    curlyE = [Float64[2.0, 0.0]]                       # one period of E
    # F has shape (T_lookahead, T) = (2, 2).
    F = build_F(curlyY, curlyD, curlyE)
    @test F[1, :] == [1.0, 2.0]
    # F[2, 1] = sum(curlyE[1] .* curlyD[1]) = 2.0 * 0.5 + 0 * 0.5 = 1.0
    # F[2, 2] = sum(curlyE[1] .* curlyD[2]) = 2.0 * 1.0 + 0 * 0.0 = 2.0
    @test F[2, 1] ≈ 1.0
    @test F[2, 2] ≈ 2.0
    # Arrays of any shape pair entry by entry, at their own eltype; `T = 1` is `curlyY` alone.
    D32, E32 = [rand(Float32, 3, 2) for _ in 1:4], [rand(Float32, 3, 2) for _ in 1:3]
    F32 = build_F(rand(Float32, 4), D32, E32)
    @test F32 isa Matrix{Float32}
    @test F32[2:end, :] ≈ [sum(E .* D) for E in E32, D in D32] rtol = 1f-6
    @test build_F([3.0], [[1.0, 2.0]], Vector{Float64}[]) == [3.0;;]
end

@testset "expectation_vectors — pure Markov chain at SS" begin
    # Two-state Markov with transition matrix P (rows = today, cols =
    # tomorrow). For pure Markov, K = P^T (forward); K^T = P (backward).
    # E_t[integrand](s) = P^t · integrand applied as a vector.
    P = [0.7 0.3; 0.3 0.7]
    layout = GriddedLayout(:z => Discrete([0.0, 1.0]))
    chain = MarkovStage(layout; axis = :z, transition_matrix = P)
    # Seed kernels at the steady state via a backward call.
    backward!(chain, zeros(2), NamedTuple())
    # Integrand: identity on z (so E_t[z | s_0 = s] is the t-step
    # forward expected value of z).
    integrand = cell -> cell.z
    Es = expectation_vectors(chain, integrand, 3)
    @test length(Es) == 3
    # E_0 = [0.0, 1.0] (identity).
    @test Es[1] ≈ [0.0, 1.0]
    # E_1[s] = sum_{s'} P[s, s'] z[s'] = P[s, 1]·0 + P[s, 2]·1 = P[s, 2].
    @test Es[2] ≈ [P[1, 2], P[2, 2]]
    # E_2 = P · E_1 (matrix product).
    @test Es[3] ≈ P * Es[2] atol = 1e-12

    # The same recursion through a chain: `(Markov ∘ Identity)`'s Kᵀ is `I · P`, so appending an
    # IdentityStage leaves the vectors where they were.
    P2 = [0.8 0.2; 0.2 0.8]
    chain2 = MarkovStage(layout; axis = :z, transition_matrix = P2) ∘ IdentityStage(layout)
    backward!(chain2, zeros(2), NamedTuple())
    Es2 = expectation_vectors(chain2, integrand, 2)
    @test length(Es2) == 2
    @test Es2[1] ≈ [0.0, 1.0]
    @test Es2[2] ≈ P2 * Es2[1] atol = 1e-12
end

@testset "expectation_vectors — a block whose two ends differ is refused by name" begin
    l2 = GriddedLayout(:z => Discrete([0.5, 1.5]))
    l3 = GriddedLayout(:z => Discrete([0.5, 1.0, 1.5]))
    rect = MarkovStage(l2, l3; axis = :z, transition_matrix = permutedims([0.5 0.3 0.2; 0.1 0.6 0.3]))
    backward!(rect, zeros(3), NamedTuple())
    @test_throws "expectation_vectors" expectation_vectors(rect, cell -> cell.z, 3)
end

@testset "seed_pullback and the by-name expectation_vectors — the index convention on a Markov chain" begin
    # On `s1 ∘ with_moments(s2; …) ∘ s3` with forward matrices `P₁, P₂, P₃`, each stage holding the
    # column-stochastic `K = Pᵀ` and acting on values as `P·V`: a start-side integrand `y` on `s2`
    # pairs with `P₁ᵀ`-propagated mass, so its seed is `P₁ y`;
    # an end-side `f` pairs one kernel later, seed `P₁ P₂ f`. The by-name vectors start at `ℰ_1`, so
    # `expectation_vectors(chain, name, T)` has `T − 1` entries, empty at `T = 1`, and the whole-block
    # recursion `𝐊ᵀ = P₁ P₂ P₃` carries each one forward.
    layout = GriddedLayout(:z => Discrete([0.0, 1.0, 2.0]))
    P₁ = [0.7 0.2 0.1; 0.2 0.6 0.2; 0.1 0.3 0.6]
    P₂ = [0.5 0.5 0.0; 0.0 0.5 0.5; 0.5 0.0 0.5]
    P₃ = [0.9 0.1 0.0; 0.1 0.8 0.1; 0.0 0.1 0.9]
    markov(P) = MarkovStage(layout; axis = :z, transition_matrix = permutedims(P))
    chain = markov(P₁) ∘
            with_moments(markov(P₂); y_start = at_start((; z) -> z^2), f_end = at_end(:z)) ∘
            markov(P₃)
    backward!(chain, zeros(3), NamedTuple())
    z = [0.0, 1.0, 2.0]
    @test seed_pullback(chain, :y_start) ≈ P₁ * z .^ 2        atol = 1e-14
    @test seed_pullback(chain, :f_end)   ≈ P₁ * P₂ * z        atol = 1e-14
    @test_throws "emits no moment named :nope" seed_pullback(chain, :nope)

    𝐊ᵀ = P₁ * P₂ * P₃
    ℰ  = expectation_vectors(chain, :f_end, 4)
    @test length(ℰ) == 3
    @test ℰ[1] ≈ P₁ * P₂ * z        atol = 1e-14
    @test ℰ[2] ≈ 𝐊ᵀ * ℰ[1]           atol = 1e-14
    @test ℰ[3] ≈ 𝐊ᵀ * 𝐊ᵀ * ℰ[1]      atol = 1e-14
    @test expectation_vectors(chain, :f_end, 1) == []

    # A moment at the END of the block with an end-side integrand seeds `𝐊ᵀ f`: the by-name
    # vectors are the function-seeded ones from their second entry on.
    tail = moments_at_end(markov(P₁) ∘ markov(P₂) ∘ markov(P₃); f = :z)
    backward!(tail, zeros(3), NamedTuple())
    ℰf = expectation_vectors(tail, cell -> cell.z, 4)
    @test expectation_vectors(tail, :f, 4) == ℰf[2:end]
    @test seed_pullback(tail, :f) ≈ 𝐊ᵀ * z atol = 1e-14
end

@testset "seed_pullback — a regridding interior stage carrying moments, start- and end-side" begin
    # `A(3→2) ∘ with_moments(B(2→3); …) ∘ C(3→3)`: the start-side seed lives on the two-level layout and
    # pulls back through `A` alone; the end-side seed lives on the three-level layout and pulls back
    # through `B` then `A`. Both land on the block's start layout, where the recursion runs.
    l3  = GriddedLayout(:z => Discrete([0.0, 1.0, 2.0]))
    l2  = GriddedLayout(:z => Discrete([0.5, 1.5]))
    P_A = [0.7 0.3; 0.2 0.8; 0.5 0.5]
    P_B = [0.6 0.3 0.1; 0.1 0.3 0.6]
    P_C = [0.9 0.1 0.0; 0.1 0.8 0.1; 0.0 0.1 0.9]
    A = MarkovStage(l3, l2; axis = :z, transition_matrix = permutedims(P_A))
    B = with_moments(MarkovStage(l2, l3; axis = :z, transition_matrix = permutedims(P_B)); y2 = at_start(:z), f3 = at_end((; z) -> z^2))
    C = MarkovStage(l3; axis = :z, transition_matrix = permutedims(P_C))
    chain = A ∘ B ∘ C
    backward!(chain, zeros(3), NamedTuple())
    z2, z3 = [0.5, 1.5], [0.0, 1.0, 2.0]
    @test seed_pullback(chain, :y2) ≈ P_A * z2              atol = 1e-15
    @test seed_pullback(chain, :f3) ≈ P_A * P_B * z3 .^ 2   atol = 1e-15
    𝐊ᵀ = P_A * P_B * P_C
    ℰ  = expectation_vectors(chain, :f3, 3)
    @test ℰ[2] ≈ 𝐊ᵀ * ℰ[1] atol = 1e-15
    # The pairings the seeds stand for: `y2` with the mass entering `B`, `f3` with the mass leaving it.
    Λ = [0.2, 0.3, 0.5]
    forward!(chain, Λ)
    compute_moments!(chain, Λ, NamedTuple())
    @test moments(chain).y2 ≈ sum(z2 .* (P_A' * Λ))                 atol = 1e-14
    @test moments(chain).f3 ≈ sum(z3 .^ 2 .* (P_B' * P_A' * Λ))     atol = 1e-14
    @test moments(chain).y2 ≈ sum(seed_pullback(chain, :y2) .* Λ)  atol = 1e-14
    @test moments(chain).f3 ≈ sum(seed_pullback(chain, :f3) .* Λ)  atol = 1e-14
end

@testset "compute_fake_news_ssj — the fake-news identity against the direct method" begin
    # The integration oracle. `J` from the driver against the direct method (FD on transition
    # paths) on the Aiyagari chain, plus the fake-news property `F[t,s] = J[t,s] − J[t−1,s−1]`.
    T   = 8
    hh  = _ssj_aiyagari()
    env = (; r = 0.03, w = 1.0)
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    @test sum(ss.Λ) ≈ 1.0 atol = 1e-10
    @test ss.moments.K_supplied > 1.0                     # an interior stationary distribution

    J = compute_fake_news_ssj(hh, env, T;
                              inputs = (:r,), outputs = (:K_supplied,), h = _SSJ_H)
    @test J isa Matrix{Float64}
    @test size(J) == (T, T)

    # The base point the driver solved for and left in the buffers. Every oracle below is built at
    # it, so a gap is the method's, not a difference of linearization points.
    V_ss, Λ_ss = copy(V_start_buffer(hh)), copy(Λ_end_buffer(hh))

    J_direct = _ssj_direct_J(hh, env, V_ss, Λ_ss, T, :r, :K_supplied)
    # THE CHAIN-END REGRESSION. Worst relative gap over all 64 cells: 2.1e-10 as delivered, against
    # a 1e-8 bar and a 1e-9 pin on the recorded number.
    @test _ssj_gap(J, J_direct) < 1e-8
    @test _ssj_gap(J, J_direct) < 1e-9
    @test J ≈ J_direct rtol = 1e-8

    # THE ACCEPTANCE GATE. `J[:, s]` for a shock date `s > 0` must have a nonzero ANTICIPATION
    # block — the entries at output dates `t < s`, which respond before the shock lands. A
    # frozen-policy contract zeroes `𝒟_u` for `u ≥ 1` and this whole triangle with it.
    # The weakest of the 28 is 7.0% of the whole matrix's largest entry as delivered.
    anticipation = [J[t, s] for s in 2:T for t in 1:(s - 1)]
    @test minimum(abs, anticipation) > 0.01 * maximum(abs, J)   # every entry, not merely their maximum
    @test minimum(abs, anticipation) > 0.05 * maximum(abs, J)   # the recorded 7.0%, pinned
    @test all(s -> abs(J[1, s]) > 0.01 * maximum(abs, J), 2:T)  # date-0 output moves for every future shock
    @test _ssj_antic(J, J_direct, T) < 1e-8

    # The fake-news property proper, measured against the DIRECT method's own anti-diagonal
    # differences. `J` is what `J_from_F` cumulated out of this same `F`, so reading `F` back
    # against `J` is arithmetic of the assembly: it pins that the driver's `seed_pullback` seeding
    # and its by-name `[ℰ_1, …, ℰ_{T−1}]` reproduce this `F`, but a wrong `ℰ` sits on both sides
    # of it and cancels. Only the direct-method form measures the object.
    YD = _ssj_YD(hh, env, V_ss, Λ_ss, T, :r, :K_supplied)
    backward!(hh, V_ss, env)                              # `expectation_vectors`' seating precondition
    ℰ  = expectation_vectors(hh, :K_supplied, T)
    ℰf = expectation_vectors(hh, cell -> cell.wealth, T)
    @test length(ℰ) == T - 1
    @test ℰ == ℰf[2:end]                                  # chain-end, end-side: `ℰ_1 = 𝐊ᵀ f` exactly
    F = build_F(YD.curlyY[:K_supplied], YD.curlyD, ℰ)
    # Worst over the 49 cells `t,s ≥ 2` as delivered: 2.1e-10 against the direct method, on a
    # scale of `maximum(abs, J_direct)` = 4.68; 3.6e-16 against `J`.
    @test maximum(abs, [F[t, s] - (J_direct[t, s] - J_direct[t - 1, s - 1]) for t in 2:T, s in 2:T]) < 1e-8
    @test maximum(abs, F[1, :] .- J_direct[1, :]) < 1e-8
    @test maximum(abs, [F[t, s] - (J[t, s] - J[t - 1, s - 1]) for t in 2:T, s in 2:T]) < 1e-12
    @test F[1, :] == J[1, :]
    @test F[2:end, :] ≈ [sum(E .* D) for E in ℰ, D in YD.curlyD] rtol = 1e-12   # the per-entry form

    # End-of-period timing, independently of `build_F`: `𝒴_u = ⟨ℰ₀, 𝒟_u⟩` at every `u`, the
    # integrand's `∂f/∂env` term vanishing because `:wealth` does not read env. Worst over the
    # eight `u` as delivered: 2.6e-11.
    @test maximum(u -> abs(YD.curlyY[:K_supplied][u] - sum(ℰf[1] .* YD.curlyD[u])), 1:T) < 1e-9

    # A one-period horizon has no rows `t ≥ 1`: the by-name vectors are empty and `J` is the
    # date-0 entry alone.
    J₁ = compute_fake_news_ssj(hh, env, 1; inputs = (:r,), outputs = (:K_supplied,), h = _SSJ_H)
    @test size(J₁) == (1, 1)
    @test J₁[1, 1] ≈ J[1, 1] atol = 1e-9
end

@testset "compute_fake_news_ssj — an env-reading integrand and the ∂f/∂env term" begin
    # The sweep reads its moments at the period's OWN env, so at `u = 0` — the shocked one — `𝒴_0`
    # carries the integrand's `⟨∂f/∂env, Λ_ss⟩` on top of `⟨ℰ₀, 𝒟_0⟩`, and at `u ≥ 1` it does not.
    # An env-free integrand zeroes that term and makes the `u = 0` env unobservable; this fixture's
    # integrand reads `env.r`, where the term is 97% of `𝒴_0`.
    T   = 6
    env = (; r = 0.03, w = 1.0)
    hh  = _ssj_aiyagari(moments = (; inc = at_end((; wealth, env) -> env.r * wealth)))
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)

    J        = compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = (:inc,), h = _SSJ_H)
    J_direct = _ssj_direct_J(hh, env, ss.V, ss.Λ, T, :r, :inc)
    # Worst relative gap over the 36 cells: 1.5e-10 as delivered. Dropping the `∂f/∂env` term
    # takes the diagonal from 2.3381 to 0.0625 and this gap to 0.95.
    @test _ssj_gap(J, J_direct) < 1e-8

    # The integrand `f = r·wealth` on the end layout, and its `∂f/∂r = wealth`, written by hand.
    W    = getproperty.(cell_array(end_layout(hh)), :wealth)
    ℰ₀   = env.r .* W
    ∂f∂r = W
    YD   = _ssj_YD(hh, env, ss.V, ss.Λ, T, :r, :inc)
    𝒴, 𝒟 = YD.curlyY[:inc], YD.curlyD
    # Worst over the five `u ≥ 1` as delivered: 1.1e-12. The `u = 0` gap is the term itself, and
    # the residual after subtracting it is 1.5e-10 — the `O(h²)` of the two-sided difference.
    @test maximum(u -> abs(𝒴[u] - sum(ℰ₀ .* 𝒟[u])), 2:T) < 1e-9
    @test abs(𝒴[1] - sum(ℰ₀ .* 𝒟[1]) - sum(∂f∂r .* ss.Λ)) < 1e-8
    @test abs(sum(∂f∂r .* ss.Λ)) > 0.5 * abs(𝒴[1])        # the term carries 𝒴_0, not a rounding effect
    # The seated field the seed is pulled from is this `f` at `env_ss`.
    backward!(hh, ss.V, env)
    @test seed_pullback(hh, :inc) ≈ expectation_vectors(hh, ℰ₀, 2)[2] atol = 1e-13
end

@testset "compute_fake_news_ssj — mass structure of 𝒟" begin
    # Columns of 𝐊 sum to 1 on a mass-conserving chain, so columns of 𝐊̇ sum to 0 and Σ𝒟ᵤ = 0
    # for every u. An aggregate identity rather than a discriminating one: it reads column sums
    # of 𝐊̇, so anything that leaves the sweep mass-conserving passes it. Where it bites is the
    # entry fixture below, whose Σ𝒟₀ is pinned to an independently computed ġ. In `:fd` it is
    # h-noise-limited, hence the relative bar.
    T   = 6
    hh  = _ssj_aiyagari()
    env = (; r = 0.03, w = 1.0)
    ss     = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    curlyD = _ssj_YD(hh, env, ss.V, ss.Λ, T, :r, :K_supplied).curlyD
    # Worst |Σ𝒟ᵤ|/‖𝒟ᵤ‖ over the six u as delivered: 8.3e-12.
    @test maximum(u -> abs(sum(curlyD[u])) / norm(curlyD[u]), 1:T) < 1e-9
    @test minimum(u -> norm(curlyD[u]), 1:T) > 1e-3       # the ratio is not vacuous

    # On an entry chain mass is not conserved: Σ𝒟₀ is the entry source's own tangent mass. Entry
    # sits last, so no downstream kernel touches ġ and the identity is exact.
    layout = GriddedLayout(:z => Discrete([0.0, 1.0]))
    entry  = MarkovStage(layout; axis = :z, transition_matrix = 0.9 .* [0.7 0.3; 0.3 0.7]) ∘
             EntryStage(layout; entry = (; z, env) -> env.inflow * (1 + z))
    hh_e   = moments_at_end(entry; pop = (; z) -> 1.0)
    env_e  = (; inflow = 0.2)
    ss_e = solve_steady_state_given_env!(hh_e, env_e; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    D_e  = _ssj_YD(hh_e, env_e, ss_e.V, ss_e.Λ, 4, :inflow, :pop).curlyD
    ġ_mass = sum(1 .+ [0.0, 1.0])                          # ∂g/∂inflow = (1 + z), summed over cells
    @test sum(D_e[1]) ≈ ġ_mass atol = 1e-9
    @test maximum(u -> abs(sum(D_e[u])), 2:4) < 1e-12     # nothing else in this chain reads env
end

@testset "compute_fake_news_ssj — 𝒟 is time-invariant across the horizon" begin
    # The date-0 innovations depend only on the anticipation distance u, so the first T₁ of a
    # T₂-long sweep are the whole of a T₁-long one.
    hh  = _ssj_aiyagari(nw = 16, wmax = 6.0)
    env = (; r = 0.03, w = 1.0)
    ss    = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    short = _ssj_YD(hh, env, ss.V, ss.Λ, 4, :r, :K_supplied)
    long  = _ssj_YD(hh, env, ss.V, ss.Λ, 9, :r, :K_supplied)
    @test maximum(u -> maximum(abs, short.curlyD[u] .- long.curlyD[u]), 1:4) < 1e-12
    @test maximum(u -> abs(short.curlyY[:K_supplied][u] - long.curlyY[:K_supplied][u]), 1:4) < 1e-12
    @test maximum(u -> maximum(abs, short.curlyD[u]), 1:4) > 1e-3
end

@testset "compute_fake_news_ssj — trivial structure and the refusals" begin
    T      = 4
    layout = GriddedLayout(:z => Discrete([0.0, 1.0]))
    markov = MarkovStage(layout; axis = :z, transition_matrix = [0.7 0.3; 0.3 0.7])
    # A bare menu-bearing leaf, taken by the derivative services as any other stage is.
    hh     = moments_at_end(markov; m = :z)
    env    = (; dummy = 1.0)
    solve_steady_state_given_env!(hh, env)

    # A constant transition matrix is a constant, not an env dependence: every channel is zero.
    J = compute_fake_news_ssj(hh, env, T; inputs = (:dummy,), outputs = (:m,))
    @test size(J) == (T, T)
    @test all(iszero, J)

    # Declared dependence is the only way env acts, and an input that is not in env is refused.
    @test_throws ArgumentError compute_fake_news_ssj(hh, env, T; inputs = (:nope,), outputs = (:m,))
    # This block declares no env fields at all, so the default input tuple is empty and says so.
    @test_throws "declares no env fields" compute_fake_news_ssj(hh, env, T; outputs = (:m,))
    @test_throws "the implemented modes are :fd and :dual" compute_fake_news_ssj(hh, env, T; inputs = (:dummy,), mode = :sideways)
    # An output the block does not emit is refused by name.
    @test_throws "outputs (:nope,) are not moments this block emits" compute_fake_news_ssj(hh, env, T; inputs = (:dummy,), outputs = (:nope,))

    # THE STEADY-STATE BASE POINT is the driver's own, not the caller's. `J` is taken AT a steady
    # state of `env_ss`, and the solver's defaults are four orders looser than that needs, so the
    # driver solves for it and the answer cannot depend on what the caller left in the buffers.
    # Each state below used to be a different wrong number, then a refusal; all four now agree.
    aiy_env = (; r = 0.03, w = 1.0)
    J_of(hh) = compute_fake_news_ssj(hh, aiy_env, T; inputs = (:r,), outputs = (:K_supplied,))
    fresh() = _ssj_aiyagari()   # the default grid: on `nw = 10` this chain's `J` is 1e-12, all noise

    reference = J_of(let hh = fresh()                       # solved tightly, at the right env
        solve_steady_state_given_env!(hh, aiy_env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL); hh
    end)
    @test reference isa Matrix{Float64}

    @test J_of(fresh()) ≈ reference rtol = 1e-8             # (a) nobody solved it
    @test J_of(let hh = fresh()                             # (b) solved at the package defaults
        solve_steady_state_given_env!(hh, aiy_env); hh
    end) ≈ reference rtol = 1e-8
    @test J_of(let hh = fresh()                             # (c) `V` tight, `Λ` at the default
        solve_steady_state_given_env!(hh, aiy_env; vfi_tol = _SSJ_TOL, lambda_tol = 1e-6); hh
    end) ≈ reference rtol = 1e-8
    @test J_of(let hh = fresh()                             # (d) converged at a DIFFERENT env
        solve_steady_state_given_env!(hh, _perturb(aiy_env, :r, 1e-4);
                                      vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL); hh
    end) ≈ reference rtol = 1e-7

    # And the seating is left where the sweeps need it: both buffers stationary at `env_ss` after
    # the call, whatever the chain was handed in.
    seated = fresh(); J_of(seated)
    V_ss, Λ_ss = copy(V_start_buffer(seated)), copy(Λ_end_buffer(seated))
    @test maximum(abs.(copy(backward!(seated, V_ss, aiy_env)) .- V_ss)) ≤ 1e-6 * (1 + maximum(abs, V_ss))
    @test maximum(abs.(copy(forward!(seated, Λ_ss)) .- Λ_ss)) ≤ 1e-10

    # A block that emits nothing has no moment surface.
    prod_layout = GriddedLayout(:z => Discrete([0.0, 1.0]), :g => Discrete([1]))
    leg() = MarkovStage(prod_layout; axis = :z, transition_matrix = [0.7 0.3; 0.3 0.7])
    @test_throws "emits no moments" compute_fake_news_ssj(product(leg(), leg(); axis = :g), env, T)
end

@testset "compute_fake_news_ssj — array-valued moments are refused by name, in every service" begin
    # The assembly is bilinear in a SCALAR moment. A moment that keeps axes (`by ≠ ()`) is
    # array-valued, and each derivative service refuses it by name before doing any work, pointing
    # at `outputs`; the scalar moments beside it stay usable.
    T   = 3
    env = (; r = 0.03, w = 1.0)
    hh  = _ssj_aiyagari(moments = (; K_supplied = at_end(:wealth), K_by = at_end(:wealth; by = :income)))
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    @test ss.moments.K_by isa Vector
    @test sum(ss.moments.K_by) ≈ ss.moments.K_supplied atol = 1e-12

    @test_throws "outputs (:K_by,) are array-valued" compute_fake_news_ssj(hh, env, T; inputs = (:r,))
    @test_throws "outputs (:K_by,) are array-valued" compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = (:K_by,))
    @test_throws "outputs (:K_by,) are array-valued" compute_steady_state_gradient(hh, env; inputs = (:r,))
    @test_throws "outputs (:K_by,) are array-valued" compute_direct_ssj(hh, fill(env, T); input = :r, s = 1, Λ_0 = ss.Λ, V_T = ss.V)
    @test compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = (:K_supplied,)) isa Matrix{Float64}
    @test keys(compute_steady_state_gradient(hh, env; inputs = (:r,), outputs = (:K_supplied,))) == Set([(:r, :K_supplied)])
    col = compute_direct_ssj(hh, fill(env, T); input = :r, s = 1, Λ_0 = ss.Λ, V_T = ss.V, outputs = (:K_supplied,))
    @test col isa NamedTuple{(:K_supplied,)} && length(col.K_supplied) == T

    # A product sums a name its factors emit, so a factor's scalar moment is a scalar output and
    # reaches every service; keeping the product axis in `by` is what makes it array-valued.
    ps = product(moments_at_end(_ssj_factor([0.7 0.3; 0.3 0.7]); w = :wealth),
                 moments_at_end(_ssj_factor([0.9 0.1; 0.1 0.9]); w = :wealth); axis = :group)
    ss_p = solve_steady_state_given_env!(ps, env)
    @test moments(ps).w isa Float64
    @test compute_fake_news_ssj(ps, env, T; inputs = (:r,)) isa Matrix{Float64}
    @test length(compute_direct_ssj(ps, fill(env, T); input = :r, s = 1, Λ_0 = ss_p.Λ, V_T = ss_p.V).w) == T
end

@testset "compute_fake_news_ssj — a ⊕-bearing chain" begin
    # The OLG class: a `product` component inside the chain. Step 2's `ℰ` recursion reaches through
    # the block-diagonal adjoint, and the driver's sweeps run on the fused tensors.
    T   = 4
    hh  = _ssj_product()
    env = (; r = 0.03, w = 1.0)
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    @test ss.moments.wealth > 0.5

    J        = compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = (:wealth,), h = _SSJ_H)
    J_direct = _ssj_direct_J(hh, env, ss.V, ss.Λ, T, :r, :wealth)
    @test size(J) == (T, T)
    # Worst relative gap over the 16 cells: 8.5e-11 as delivered.
    @test _ssj_gap(J, J_direct) < 1e-8
    @test minimum(abs, [J[t, s] for s in 2:T for t in 1:(s - 1)]) > 0.01 * maximum(abs, J)

    curlyD = _ssj_YD(hh, env, ss.V, ss.Λ, T, :r, :wealth).curlyD
    @test maximum(u -> abs(sum(curlyD[u])) / norm(curlyD[u]), 1:T) < 1e-9
end

@testset "seed_pullback — the product-embedded seed on the ⊕ fixture" begin
    # Each factor's own moment `w` is embedded in its own `:group` slice of the fused start layout,
    # so the product's seed is the block-diagonal `𝐊ᵀ wealth`. Attaching `wealth` again AFTER the
    # join routes into the same factors the same way (case 1: before- and after-join attachment are
    # mechanically identical on a product), so its seed is the same field, and the function-seeded
    # recursion's second vector.
    env = (; r = 0.03, w = 1.0)
    ps  = product(moments_at_end(_ssj_factor([0.7 0.3; 0.3 0.7]); w = :wealth),
                  moments_at_end(_ssj_factor([0.9 0.1; 0.1 0.9]); w = :wealth); axis = :group)
    ss  = solve_steady_state_given_env!(ps, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    @test ss.moments.w ≈ sum(moments(c).w for c in ps.buffer.components)

    E    = seed_pullback(ps, :w)
    pdim = axis_position(start_layout(ps), :group)
    @test size(E) == layout_size(start_layout(ps))
    for (i, c) in enumerate(ps.buffer.components)
        @test selectdim(E, pdim, i:i) == seed_pullback(c, :w)        # each factor's seed, in its slice
    end
    @test E == expectation_vectors(ps, cell -> cell.wealth, 2)[2]      # the block-diagonal `𝐊ᵀ wealth`

    after = with_moments(ps; wealth = at_end(:wealth))
    backward!(after, ss.V, env)
    # 8.9e-16 as delivered: the same operator applied to the same field, summed in a different order.
    @test maximum(abs, seed_pullback(after, :wealth) .- E) < 1e-13
    @test length(expectation_vectors(after, :wealth, 3)) == 2
end

@testset "compute_fake_news_ssj — interior moments, start- and end-side, against the direct method" begin
    # Moments attached to the receipt stage, in the middle of the chain. Its start-side moments pair
    # with the distribution AFTER the income shock, its end-side moment with the cash on hand it
    # produces; the chain-end moment keeps `K_supplied`. Each seed is the integrand pulled back
    # through the components before its own leaf — a genuinely different `ℰ_1` per moment, so the
    # index convention of §4 is measured here rather than shifting with `𝐊ᵀ f` as at the chain end.
    T   = 8
    env = (; r = 0.03, w = 1.0)
    (; shock, receipt, saves) = _ssj_stages()
    hh  = moments_at_end(shock ∘ with_moments(receipt; A_lag = at_start(:wealth),
                                             YW    = at_start((; wealth, income) -> income * wealth),
                                             M     = at_end(:wealth)) ∘ saves;
                   K_supplied = :wealth)
    @test moment_names(hh) === (:A_lag, :YW, :M, :K_supplied)
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    @test ss.moments.A_lag ≈ ss.moments.K_supplied atol = 1e-9     # one Λ iterate apart, within tol
    @test ss.moments.M > ss.moments.A_lag                          # cash on hand exceeds the assets it came from

    outs = (:A_lag, :YW, :M, :K_supplied)
    J_fd   = compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = outs, h = _SSJ_H)
    J_dual = compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = outs, mode = :dual)
    V_ss, Λ_ss = copy(V_start_buffer(hh)), copy(Λ_end_buffer(hh))
    # Worst relative gaps against the direct method as delivered: `A_lag` 1.8e-10, `YW` 1.9e-10,
    # `M` 1.9e-10, `K_supplied` 2.1e-10; `:dual` against `:fd` under 1.5e-11 for all four.
    for o in outs
        J_direct = _ssj_direct_J(hh, env, V_ss, Λ_ss, T, :r, o)
        @test _ssj_gap(J_fd[(:r, o)], J_direct)   < 1e-8
        @test _ssj_gap(J_dual[(:r, o)], J_direct) < 1e-8
        @test _ssj_gap(J_dual[(:r, o)], J_fd[(:r, o)]) < 1e-8
        @test maximum(abs, J_direct) > 1.0                    # none of the four is vacuously flat
    end

    # THE OFF-BY-ONE GUARD. `A_lag` at date `t` is `K_supplied` at date `t − 1`: the wealth the
    # income shock receives is the wealth the savings stage left last period. Its Jacobian is the
    # chain-end one shifted down a row, and its date-0 row is exactly zero — predetermined. Seeding
    # `ℰ_1` as if it were `ℰ_0` would shift this by a period; 4.7e-11 as delivered.
    JA, JK = J_fd[(:r, :A_lag)], J_fd[(:r, :K_supplied)]
    @test all(iszero, JA[1, :])
    @test maximum(abs, JA[2:T, :] .- JK[1:(T - 1), :]) < 1e-9
    @test maximum(abs, JA[2:T, :]) > 1.0
end

@testset "compute_fake_news_ssj — a `cell` integrand: consumption through the savings choice" begin
    # `C = wealth − cell.destinations` on the consumption-savings stage, paired with the cash on hand
    # entering it. Its date-0 row carries the paper's `∂y/∂v` term through the choice's tangent, and
    # its seed is the seated `y` pulled back through the shock and the receipt. `C = M − A` cell by cell, so
    # the three Jacobians are linearly related, and the direct method is the oracle for each.
    T   = 8
    env = (; r = 0.03, w = 1.0)
    (; shock, receipt, saves) = _ssj_stages()
    hh  = shock ∘ receipt ∘ with_moments(saves; M = at_start(:wealth),
                                            C = at_start((; wealth, cell) -> wealth - cell.destinations),
                                            A = at_end(:wealth))
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    @test ss.moments.C ≈ ss.moments.M - ss.moments.A atol = 1e-12
    @test ss.moments.C > 0.5

    outs   = (:M, :C, :A)
    J_fd   = compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = outs, h = _SSJ_H)
    J_dual = compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = outs, mode = :dual)
    V_ss, Λ_ss = copy(V_start_buffer(hh)), copy(Λ_end_buffer(hh))
    J_direct = Dict(o => _ssj_direct_J(hh, env, V_ss, Λ_ss, T, :r, o) for o in outs)
    # Worst relative gaps as delivered — `C`: `:fd` 1.3e-10 and `:dual` 1.5e-10 against the direct
    # method, `:dual` against `:fd` 3.9e-11 at the documented `h`; `M` and `A` at 1.9e-10 / 2.1e-10.
    for o in outs
        @test _ssj_gap(J_fd[(:r, o)],   J_direct[o]) < 1e-8
        @test _ssj_gap(J_dual[(:r, o)], J_direct[o]) < 1e-8
        @test _ssj_gap(J_dual[(:r, o)], J_fd[(:r, o)]) < 1e-8
    end
    @test maximum(abs, J_direct[:C]) > 0.5                    # the consumption response is not flat
    @test all(s -> abs(J_dual[(:r, :C)][1, s]) > 0.01 * maximum(abs, J_dual[(:r, :C)]), 2:T)   # date-0 C anticipates

    # `C = M − A` survives the assembly: exactly in `:dual` (9.4e-16), to FD roundoff in `:fd` (5.6e-11).
    @test maximum(abs, J_dual[(:r, :C)] .- (J_dual[(:r, :M)] .- J_dual[(:r, :A)])) < 1e-13
    @test maximum(abs, J_fd[(:r, :C)]   .- (J_fd[(:r, :M)]   .- J_fd[(:r, :A)]))   < 1e-9

    # The exactness statement on the anticipation block, as for the chain-end moment: at `h = 1e-3`
    # `:fd` re-solves across an argmax node switch (5.9e-3) where the seated tangent does not
    # (9.8e-11); at `h = 1.25e-4` FD is back in its `O(h²)` regime and `:dual` is still 27× closer.
    antic_dual = _ssj_antic(J_dual[(:r, :C)], J_direct[:C], T)
    fd_at(h)   = _ssj_antic(compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = (:C,), h), J_direct[:C], T)
    @test fd_at(1e-3)    > 1e-3
    @test antic_dual     < 1e-6 * fd_at(1e-3)
    @test fd_at(1.25e-4) > 10 * antic_dual
    @test antic_dual     < 1e-8
end

@testset "compute_fake_news_ssj — the ∂f/∂env term on an interior moment" begin
    # An env-reading integrand on the receipt stage, in the middle of the chain: `r × cash on hand`.
    # Its `𝒴_0` is the `⟨∂f/∂r, Λ_M⟩` term plus the WITHIN-PERIOD channel through the receipt's
    # own kernel, `⟨f, Ȧ Λ_ss⟩`, and nothing else: the components before this leaf are exogenous,
    # so at `u ≥ 1` neither the integrand nor the prefix moves and `𝒴_u` is exactly zero — this
    # moment anticipates only through `𝒟_u`, in the rows `t ≥ 1`.
    T   = 6
    env = (; r = 0.03, w = 1.0)
    (; shock, receipt, saves) = _ssj_stages()
    hh  = shock ∘ moments_at_end(receipt; inc = (; wealth, env) -> env.r * wealth) ∘ saves
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)

    J        = compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = (:inc,), h = _SSJ_H)
    J_direct = _ssj_direct_J(hh, env, ss.V, ss.Λ, T, :r, :inc)
    # Worst relative gap over the 36 cells: 1.2e-10 as delivered.
    @test _ssj_gap(J, J_direct) < 1e-8
    @test maximum(abs, J[1, 2:T]) == 0.0                     # date-0 `inc` is predetermined
    @test maximum(abs, J[2:T, 2:T]) > 0.1                    # but it anticipates through `Λ`

    𝒴 = _ssj_YD(hh, env, ss.V, ss.Λ, T, :r, :inc).curlyY[:inc]
    @test maximum(abs, 𝒴[2:T]) == 0.0

    # The decomposition of `𝒴_0`, with the prefix `shock ∘ receipt` rebuilt by hand at `env ± h`.
    W      = getproperty.(cell_array(end_layout(receipt)), :wealth)
    prefix = _ssj_stages().shock ∘ _ssj_stages().receipt
    function Λ_M(δ)                                          # the distribution the moment pairs with
        backward!(prefix, zero(ss.V), _perturb(env, :r, δ))
        return copy(forward!(prefix, ss.Λ))
    end
    term    = sum(W .* Λ_M(0.0))                             # ⟨∂f/∂r, Λ_M⟩
    channel = sum((env.r .* W) .* (Λ_M(+_SSJ_H) .- Λ_M(-_SSJ_H)) ./ (2 * _SSJ_H))
    # Residual 1.6e-13 as delivered; the term is 98% of `𝒴_0` and the channel the other 2%.
    @test abs(𝒴[1] - term - channel) < 1e-9
    @test abs(term)    > 0.5 * abs(𝒴[1])
    @test abs(channel) > 1e-3
end

@testset "compute_fake_news_ssj — :dual against :fd, and the block it is exact on" begin
    # `:dual` sweeps one tangent-seated Dual chain and reads `(𝒟, 𝒴)` off the partials, so `h` never
    # enters. The oracles are the same two `:fd` faces: the driver's own `:fd` lane, and the direct
    # method (FD on transition paths).
    T   = 8
    hh  = _ssj_aiyagari()
    env = (; r = 0.03, w = 1.0)
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)

    J_dual = compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = (:K_supplied,), mode = :dual)
    J_fd   = compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = (:K_supplied,), h = _SSJ_H)
    @test J_dual isa Matrix{Float64}
    @test size(J_dual) == (T, T)
    # 1.4e-11 relative as delivered. Both modes sweep from the SAME `(V_ss, Λ_ss)`, so the solve's
    # own convergence error is common-mode and drops out: the gap is flat in the steady-state
    # tolerance (1.11e-11 … 1.65e-11 across `vfi_tol = lambda_tol` from 1e-6 to 1e-13) and is `:fd`'s
    # `O(h²)`. Against the RE-SOLVED direct method the convergence floor does bite, and the fixture
    # solves to 1e-11 for it: at the package defaults that comparison caps at 2.2e-5.
    @test _ssj_gap(J_dual, J_fd) < 1e-8

    J_direct = _ssj_direct_J(hh, env, ss.V, ss.Λ, T, :r, :K_supplied)
    # Worst relative gap over all 64 cells: 2.0e-10 as delivered.
    @test _ssj_gap(J_dual, J_direct) < 1e-8

    # THE EXACTNESS STATEMENT, on the anticipation block `t < s`. At the default `h = 1e-5` both
    # modes sit on the direct method's own convergence floor — 1.89e-10 for `:dual`, 1.72e-10 for
    # `:fd` over the 28 entries — and comparing them there reads noise. Two coarser `h` separate
    # them, by different mechanisms, so both are asserted.
    antic(J) = _ssj_antic(J, J_direct, T)
    fd_at(h) = antic(compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = (:K_supplied,), h))

    # (a) `h = 1e-3` is inside the argmax NODE-SWITCH regime: `:fd` re-solves across a switch and
    # carries the step (2.35e-2), where the seated tangent cannot. Not truncation — the gap is flat
    # in `h` through here, and O(h²) truncation at this `h` would be ~2.4e-7.
    @test fd_at(1e-3)   > 1e-3
    @test antic(J_dual) < 1e-6 * fd_at(1e-3)

    # (b) `h = 1.25e-4` is where FD is back in its own O(h²) regime (ratio 3.90 per halving), and
    # this is the `h` at which the exactness claim means what it says: 3.70e-9 for `:fd` against
    # 1.89e-10 for `:dual`, a genuine 20×.
    @test fd_at(1.25e-4) > 10 * antic(J_dual)
    @test antic(J_dual)  < 1e-8

    # The WP5 oracle re-run in `:dual`: end-of-period timing (`𝒴_u = ⟨ℰ₀, 𝒟_u⟩` at every u, the
    # `∂f/∂env` term vanishing because `:wealth` does not read env), the fake-news identity against
    # the direct method's own anti-diagonal differences, and the mass structure of `𝒟`.
    YD = _ssj_YD(hh, env, ss.V, ss.Λ, T, :r, :K_supplied; mode = :dual)
    backward!(hh, ss.V, env)                              # `expectation_vectors`' seating precondition
    ℰf = expectation_vectors(hh, cell -> cell.wealth, T)
    ℰ  = expectation_vectors(hh, :K_supplied, T)
    F  = build_F(YD.curlyY[:K_supplied], YD.curlyD, ℰ)
    @test F[2:end, :] ≈ [sum(E .* D) for E in ℰ, D in YD.curlyD] rtol = 1e-12   # the per-entry form
    @test maximum(u -> abs(YD.curlyY[:K_supplied][u] - sum(ℰf[1] .* YD.curlyD[u])), 1:T) < 1e-12   # 2.2e-16
    @test maximum(abs, [F[t, s] - (J_direct[t, s] - J_direct[t - 1, s - 1]) for t in 2:T, s in 2:T]) < 1e-8
    @test maximum(abs, F[1, :] .- J_direct[1, :]) < 1e-8
    # Σ𝒟ᵤ = 0 on a mass-conserving chain, and in `:dual` there is no h-noise to relax the bar to.
    @test maximum(u -> abs(sum(YD.curlyD[u])) / norm(YD.curlyD[u]), 1:T) < 1e-14   # 1.3e-16
end

@testset "compute_fake_news_ssj — :dual through a seated Mixing policy" begin
    # The reason a Dual `θ*` is seated at all: the FORWARD routes mass by it, so `Λ̇` carries
    # `K̇Λ_ss` through `θ̇`. `:fd` gets that channel by re-optimizing in each lane; `:dual` gets it
    # from the Fenchel tangent. Agreement is the gate on the tangent, in both channels that move
    # `θ*` — `:r` through `V_end`, `:κ` through the cost's own env argument.
    T   = 5
    hh  = _ssj_mixing()
    env = (; r = 0.03, w = 1.0, κ = 1.0)
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    @test count(θ -> 0 < θ < 1, _ssj_θ(hh)) == 16         # half the cells seat interior: θ̇ ≠ 0 there
    @test maximum(_ssj_θ(hh)) > 0.5

    for input in (:r, :κ)
        J_dual   = compute_fake_news_ssj(hh, env, T; inputs = (input,), outputs = (:K_supplied,), mode = :dual)
        J_fd     = compute_fake_news_ssj(hh, env, T; inputs = (input,), outputs = (:K_supplied,), h = _SSJ_H)
        J_direct = _ssj_direct_J(hh, env, ss.V, ss.Λ, T, input, :K_supplied)
        # Worst relative gap as delivered: `:r` 3.2e-11 / 9.7e-11, `:κ` 1.8e-10 / 2.8e-10.
        @test _ssj_gap(J_dual, J_fd)     < 1e-8
        @test _ssj_gap(J_dual, J_direct) < 1e-8
        @test maximum(abs, J_dual) > 1e-3                 # the channel is not vacuously flat
    end

    # Chunking is a partition of the input list, not a second lane: `n_dual` sweeps one Dual chain
    # of that many partials, and the Jacobians are identical whichever way the inputs fall.
    wide   = compute_fake_news_ssj(hh, env, T; inputs = (:r, :κ), outputs = (:K_supplied,), mode = :dual)
    narrow = compute_fake_news_ssj(hh, env, T; inputs = (:r, :κ), outputs = (:K_supplied,), mode = :dual, n_dual = 1)
    @test Set(keys(wide)) == Set([(:r, :K_supplied), (:κ, :K_supplied)])
    # 8.8e-16 relative as delivered — a few ulps of reassociation, nothing else.
    @test maximum(k -> _ssj_gap(wide[k], narrow[k]), keys(wide)) < 1e-12
end

@testset "compute_fake_news_ssj — tangent-level duality on the three operator classes" begin
    # `⟨Kᵀ V_end, Λ_start⟩ = ⟨V_end, K Λ_start⟩` for the SEATED Dual kernel, in the value lane and
    # in the partials, with the affine terms of the primal verbs written down rather than tolerated.
    # `MixingStage`'s backward writes `V_start = K_θᵀ V_end − c(θ*)`, so the flow payoff enters as
    # `⟨c(θ*), Λ_start⟩` — evaluated at the LIVE Dual `θ*`, which makes the same term correct in
    # both lanes, since `c′(θ*) = y` is the stage's own Fenchel condition. `EntryStage`'s forward is
    # `Λ_end = K Λ_start + g`, adding `⟨V_end, g⟩`. Mixing leads each chain so its `Λ_in` IS
    # `Λ_start`; the correction is the whole gap, 3.6e-3 … 0.92 uncorrected against 2.3e-16 with it.
    lay = GriddedLayout(:z => Discrete([0.5, 1.0, 1.5, 2.0]))
    P_A = [0.7 0.2 0.1 0.0; 0.1 0.6 0.2 0.1; 0.1 0.2 0.5 0.2; 0.0 0.1 0.3 0.6]
    P_B = [0.4 0.3 0.2 0.1; 0.5 0.3 0.1 0.1; 0.6 0.2 0.1 0.1; 0.7 0.2 0.1 0.0]
    env = (; κ = 2.5, inflow = 0.2)
    mixer(A, B) = MixingStage(lay; axis = :z, K_A = permutedims(A), K_B = permutedims(B),
                              cost = _ssj_mix_cost)
    V_val, V_tan, Λ_start = [0.9, 0.2, 0.7, 0.35], [0.2, -0.5, 0.9, 0.4], [0.4, 0.3, 0.2, 0.1]
    g_entry = [env.inflow * (1 + z) for z in [0.5, 1.0, 1.5, 2.0]]

    fixtures = (
        ("mass-conserving", mixer(P_A, P_B) ∘ MarkovStage(lay; axis = :z, transition_matrix = permutedims(P_A)), 0.0),
        ("sub-stochastic exit", RetentionStage(lay; axis = :z, exit_kernel = 0.6 .* permutedims(P_B),
                                               cost = _ssj_mix_cost) ∘
                                MarkovStage(lay; axis = :z, transition_matrix = permutedims(P_A)), 0.0),
        ("affine entry", mixer(P_A, P_B) ∘ EntryStage(lay; entry = (; z, env) -> env.inflow * (1 + z)), g_entry),
    )
    masses = map(fixtures) do (name, chain, g)
        chain_d = lift_jacobian(chain; n_dual = 1)
        D       = eltype(V_start_buffer(chain_d))
        V_end   = Dual{tagtype(D)}.(V_val, V_tan)
        Λ_s     = D.(Λ_start)
        V_st    = copy(backward!(chain_d, V_end, env))     # seats every kernel, θ* among them
        Λ_e     = copy(forward!(chain_d, Λ_s))
        θ       = persisted(first(chain_d.buffer.stages)).θstar
        raw     = sum(V_end .* Λ_e) - sum(V_st .* Λ_s)
        gap     = raw - sum(_ssj_mix_cost.(θ; env) .* Λ_s) - sum(V_end .* g)
        @testset "$name" begin
            @test abs(value(gap))              < 1e-10
            @test abs(partials(gap, 1))        < 1e-10
            @test maximum(abs, partials.(θ, 1)) > 1e-3     # the seated θ* really does carry a tangent
            @test abs(value(raw))              > 1e-3      # the correction is load-bearing, not a rounding term
        end
        sum(value.(Λ_e)) / sum(Λ_start)
    end
    # The three classes are distinct in what the forward does to mass: conserved, leaking, grown.
    @test masses[1] ≈ 1.0 atol = 1e-12
    @test masses[2] < 0.95
    @test masses[3] > 1.5
end

@testset "the grade matrix in the fake-news and gradient services: :fd warns by name, :dual refuses" begin
    # A `:wrong_object` factor buried inside a `⊕` component — the OLG shape. The service names the
    # offending STAGE, which is what a caller can act on, rather than the product that holds it.
    lay = GriddedLayout(:z => Discrete([0.0, 1.0]), :g => Discrete([1]))
    leg() = MarkovStage(lay; axis = :z, transition_matrix = [0.7 0.3; 0.3 0.7]) ∘
            ArgmaxStage(lay; axis = :z, reward = [0.0 0.0; -Inf -Inf])
    # `m` on a raw product would stack one value per factor (case 1), which every derivative service
    # refuses as array-valued; a trailing `IdentityStage` on the product's own (unchanged) boundary
    # layout keeps the block's two ends equal and gives `m` a non-product leaf to pair against.
    ps  = product(leg(), leg(); axis = :g)
    hh  = moments_at_end(ps ∘ IdentityStage(end_layout(ps)); m = :z)
    env = (; dummy = 1.0)
    solve_steady_state_given_env!(hh, env)
    @test tangent_grade(hh) === :wrong_object

    J = @test_logs (:warn, r"ArgmaxStageSpec") match_mode = :any compute_fake_news_ssj(hh, env, 3; inputs = (:dummy,))
    @test J isa Matrix{Float64}
    @test_throws "ArgmaxStageSpec" compute_fake_news_ssj(hh, env, 3; inputs = (:dummy,), mode = :dual)
    @test_throws "mode = :fd" compute_fake_news_ssj(hh, env, 3; inputs = (:dummy,), mode = :dual)

    # The warning is a property of the number each call returns, and `:fd` is the remedy the `:dual`
    # refusal above points at — so every call raises it, over any number of chains. A per-call-site
    # cap would announce the first hard-argmax chain of the session and none of the rest.
    other = moments_at_end(MarkovStage(lay; axis = :z, transition_matrix = [0.6 0.4; 0.4 0.6]) ∘
                           ArgmaxStage(lay; axis = :z, reward = [-Inf -Inf; 0.0 0.0]);
                           m = :z)
    solve_steady_state_given_env!(other, env)
    logs = TestLogger()
    with_logger(logs) do
        compute_fake_news_ssj(hh, env, 3; inputs = (:dummy,))
        compute_fake_news_ssj(other, env, 3; inputs = (:dummy,))
        compute_fake_news_ssj(hh, env, 3; inputs = (:dummy,))
    end
    @test count(r -> occursin("wrong_object", r.message), logs.logs) == 3

    # The gradient service reads the same grade matrix from the other side. Its default is `:fd`,
    # which re-solves the primal and so does carry a hard argmax's threshold flux — h-fragilely,
    # within `h` of a switch — and therefore WARNS rather than refusing. Differentiating the fixed
    # point is out of scope, and asking for `:dual` says so by name.
    g = @test_logs (:warn, r"ArgmaxStageSpec") match_mode = :any compute_steady_state_gradient(
            hh, env; inputs = (:dummy,))
    @test g isa Dict{Tuple{Symbol, Symbol}, Float64}
    @test_throws "out of scope" compute_steady_state_gradient(hh, env; inputs = (:dummy,), mode = :dual)
end


# The steady-state gradient and the path tangents #
#-------------------------------------------------#

@testset "compute_steady_state_gradient — ∂K_supplied/∂r against an independent re-solve" begin
    # Layer 1's success criterion (plan §11): the permanent-shock comparative static that the
    # frozen-policy contract got 61.3% too small (study `02b` §E2). The steady state is a fixed
    # point, so it is not differentiated — the driver re-solves at `env_ss ± h`, and the oracle is a
    # central difference written here over FRESH chains, sharing none of the driver's plumbing.
    hh  = _ssj_aiyagari(; nw = 60,
                        moments = (; K_supplied = at_end(:wealth), mass = at_end((; wealth) -> 1.0)))
    env = (; r = 0.03, w = 1.0)
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    @test ss.moments.mass ≈ 1.0 atol = 1e-10

    g(h) = compute_steady_state_gradient(hh, env; inputs = (:r, :w), h,
                                         vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    @test g(_SSJ_H) isa Dict{Tuple{Symbol, Symbol}, Float64}
    @test Set(keys(g(_SSJ_H))) == Set([(:r, :K_supplied), (:r, :mass), (:w, :K_supplied), (:w, :mass)])

    "Central difference over fresh chains — no driver code on this path."
    function oracle(input, h)
        lane(δ) = solve_steady_state_given_env!(_ssj_aiyagari(; nw = 60),
                      _perturb(env, input, δ); vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL).moments.K_supplied
        return (lane(h) - lane(-h)) / (2h)
    end

    # The best `h` is INPUT-SCALED: the error is `O(h²) + O(ε/h)` with `ε` the solve floor in the
    # MOMENT, and a step at `w = 1.0` moves `K_supplied` ~55× less than the same step at `r = 0.03`,
    # so the floor bites 55× sooner. `:r` bottoms at 3e-5…1e-5, `:w` at 3e-4; at a shared `h = 1e-5`
    # the `:w` row is already 1.5e-4 off. A single `h` cannot serve both.
    # 2.7e-6 and 5.1e-6 as delivered: the driver re-solves from the chain's warm buffers and the
    # oracle from cold ones, so the two land at different points inside `_SSJ_TOL`. That spread is
    # the solve floor, not the method.
    @test g(1e-5)[(:r, :K_supplied)] ≈ oracle(:r, 1e-5) rtol = 1e-4
    @test g(3e-4)[(:w, :K_supplied)] ≈ oracle(:w, 3e-4) rtol = 1e-4
    @test g(1e-5)[(:r, :K_supplied)] > 100        # the channel is large, not a rounding term

    # Total mass is conserved at every `env`, so its gradient is structurally zero — free of any
    # oracle. A re-solve gets it to the difference of two solve residuals.
    @test abs(g(1e-5)[(:r, :mass)]) < 1e-6
end

@testset "a Dual-eltype iterate is refused at the fixed point" begin
    # THE SCOPE GATE. Forward-mode AD differentiates the program that ran, and a fixed-point loop's
    # trip count is chosen by a comparison AD does not see. Warm-started at a converged primal the
    # value lane is stationary, the stopping rule reads it, and the solve returns after one pass with
    # a tangent that never iterated — silently. Differentiating a fixed point is a separate problem
    # with a separate method; this package refuses rather than answers it.
    hh  = _ssj_aiyagari()
    env = (; r = 0.03, w = 1.0)
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    TD    = Dual{FakeNewsTag, Float64, 1}
    chain = with_eltype(hh, TD)
    env_d = _seed_env(env, (:r,), TD)

    @test_throws "Dual-eltype iterate is refused" solve_vfi_steady_state_given_env!(
        chain, env_d; V_init = TD.(ss.V), tol = 1e-10)
    @test_throws "Dual-eltype iterate is refused" solve_lambda_steady_state_given_env!(
        chain; Λ_init = TD.(ss.Λ), tol = 1e-10)
    @test_throws "Dual-eltype iterate is refused" solve_steady_state_given_env!(
        lift_jacobian(_ssj_aiyagari()), env_d)
    # The Float64 lane is untouched: same call, no tangents, still solves.
    @test solve_vfi_steady_state_given_env!(hh, env; V_init = ss.V, tol = 1e-10).converged

    # CF-25: tangent-level duality on the stages WP6/WP6b/WP7 rewrote — `InterpKernel`,
    # `ContinuousArgmaxStage`, `PointwiseScaleStage` — which no fixture had reached at Dual eltype.
    # These are SINGLE applications, not fixed points, so they carry tangents and are in scope.
    # `𝐊ᵀ` is β-free on both sides, so the identity closes with no correction term.
    Λ_s, V_e = TD.(ss.Λ), TD.(ss.V)
    backward!(chain, V_e, env_d)          # ONE application seats the Dual kernels; not a fixed point
    E, Λ_e   = copy(forward_adjoint!(chain, V_e)), copy(forward!(chain, Λ_s))
    gap      = sum(E .* Λ_s) - sum(V_e .* Λ_e)
    @test abs(value(gap))       < 1e-12       # 1.1e-16, at a scale of 0.747
    @test abs(partials(gap, 1)) < 1e-11       # 2.7e-15
    @test maximum(abs, partials.(E, 1)) > 1   # 15.7 — neither side is vacuously untangent
end

@testset "compute_direct_ssj — a column against FD, and the whole matrix against the fake-news route" begin
    # The transition chains are built at `eltype(V_T)`, so a Dual `V_T` and a tangent seeded on one
    # date's env field replay the whole path in the tangent lane. The oracle is the same FD-on-paths
    # direct method the fake-news driver is measured against: both replay the same transition, so
    # the steady-state solve error is common-mode and only `h` separates them.
    T, s = 6, 3
    hh  = _ssj_aiyagari()
    env = (; r = 0.03, w = 1.0)
    ss  = solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)

    col = compute_direct_ssj(hh, fill(env, T); input = :r, s, Λ_0 = ss.Λ, V_T = ss.V)
    @test col isa NamedTuple{(:K_supplied,)}
    J_direct = _ssj_direct_J(hh, env, ss.V, ss.Λ, T, :r, :K_supplied)
    # Worst relative gap over the six output dates: 1.6e-11 as delivered.
    @test maximum(abs, col.K_supplied .- J_direct[:, s]) / maximum(abs, J_direct[:, s]) < 1e-8
    @test maximum(abs, col.K_supplied) > 1.0              # the column is not vacuously flat

    # The package's two exported routes to `J`, column by column, at the base point the fake-news
    # driver seated. Neither side carries an `h`, and they agree to 1.7e-10 — the same floor the FD
    # oracles hit, which places that floor in the base point's residual and not in the FD step.
    J_fake     = compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = (:K_supplied,), mode = :dual)
    V_ss, Λ_ss = copy(V_start_buffer(hh)), copy(Λ_end_buffer(hh))
    J_path     = stack([compute_direct_ssj(hh, fill(env, T); input = :r, s = σ,
                                           Λ_0 = Λ_ss, V_T = V_ss).K_supplied for σ in 1:T])
    @test _ssj_gap(J_fake, J_path) < 1e-8
    @test maximum(abs, J_fake) > 1.0                      # not a comparison of two zero matrices

    @test_throws "outside the 1:$T path" compute_direct_ssj(hh, fill(env, T); input = :r, s = T + 1,
                                                            Λ_0 = ss.Λ, V_T = ss.V)
end

@testset "compute_fake_news_ssj — an env-reading field refills where env moves, whatever T" begin
    # The anticipation sweep's env moves twice per lane, at `u = 0` and `u = 1`; the chain's income
    # receipt reads `env`, so its field is refilled at those two sweeps and at no other. The utility
    # is counted beside it: env-free, it fills only as a lane rebuilds, which is the other way a
    # count could pick up `T`.
    hh  = _ssj_aiyagari()
    env = (; r = 0.03, w = 1.0)
    solve_steady_state_given_env!(hh, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    fills(T; mode) = (SSJ_FILLS[] = 0;
                      compute_fake_news_ssj(hh, env, T; inputs = (:r,), outputs = (:K_supplied,), h = _SSJ_H, mode);
                      SSJ_FILLS[])
    for mode in (:fd, :dual)
        n = fills(4; mode)
        @test n > 0
        @test fills(16; mode) == n
        @test fills(64; mode) == n
    end
end

@testset "the fake-news drivers on a Float32 block — one precision end to end" begin
    # The step rides the block's precision, so the `:fd` lanes, the `F` they assemble and the
    # cumulated `J` are all `Float32`: the exporter hands `F` over at its assembly's eltype, which is
    # the precision, and cumulating what it returns is the Jacobian with nothing rounded in between.
    T   = 40
    hh  = with_precision(_ssj_aiyagari(), Float32)
    env = (; r = 0.03, w = 1.0)
    kw  = (; inputs = (:r,), outputs = (:K_supplied,), mode = :fd, h = HouseholdStages._default_fd_step(hh),
             allow_wide_step = false, n_dual = 1)      # the internal takes every keyword

    # One solve, re-seated before each route, so all three run from the same base point exactly.
    _fake_news_matrices("compute_fake_news_ssj", hh, env, T; kw...)
    V_ss, Λ_ss = copy(V_start_buffer(hh)), copy(Λ_end_buffer(hh))
    reseat() = (copyto!(V_start_buffer(hh), V_ss); copyto!(Λ_end_buffer(hh), Λ_ss))

    reseat(); F        = only(values(_fake_news_matrices("compute_fake_news_ssj", hh, env, T; kw...)))
    reseat(); J        = compute_fake_news_ssj(hh, env, T; kw...)
    reseat(); F_driver = compute_fake_news_matrix(hh, env, T; kw...)

    @test eltype(F) === Float32                                   # the lanes ride the precision
    @test J isa Matrix{Float32}                                   # and so does the Jacobian
    @test F_driver isa Matrix{Float32} && F_driver == F           # the exporter hands over the assembly's
    @test J_from_F(F_driver) == J                                 # cumulating it is the Jacobian, exactly
    # Neither equality is vacuous: the cumulation moves nearly every entry, on a matrix of real size.
    @test count(!=(0), J .- F) > 0.9 * length(J)
    @test maximum(abs, J) > 1

    # An explicit step at the precision is the default, to the bit.
    reseat(); @test compute_fake_news_ssj(hh, env, T; kw..., h = 1.0f-4) == J

    # `allow_wide_step` is the escape hatch to the wider arithmetic: the assembly rides `Float64`,
    # the finished `J` still narrows to the precision, and cumulating a NARROWED `F` is a different
    # matrix — which is why the exporter hands `F` over at its assembly's eltype and not the block's.
    wide = (; kw..., h = 1e-5, allow_wide_step = true)
    reseat(); F_wide = compute_fake_news_matrix(hh, env, T; wide...)
    reseat(); J_wide = compute_fake_news_ssj(hh, env, T; wide...)
    @test F_wide isa Matrix{Float64}
    @test J_wide isa Matrix{Float32}
    @test Float32.(J_from_F(F_wide)) == J_wide
    @test maximum(abs, Float64.(J_wide) .- J_from_F(Float32.(F_wide))) > 1e-9 * maximum(abs, Float64.(J_wide))
end

@testset "the finite-difference step rides the block's precision" begin
    # A quantity a solver is handed is typed off the precision it is
    # handed. The step is one of those, so the default carries the block's precision and a step the
    # precision cannot represent is refused by name rather than allowed to widen the assembly.
    hh64 = _ssj_aiyagari()
    hh32 = with_precision(hh64, Float32)
    env  = (; r = 0.03, w = 1.0)
    kw   = (; inputs = (:r,), outputs = (:K_supplied,))

    @test _default_fd_step(hh64) === 1e-5
    @test _default_fd_step(hh32) === 1.0f-4

    # Converting rather than promoting is the whole content of the refusal, so the resolver is pinned
    # on each side of it: narrower floats, `Int`s and `Rational`s convert; a wider float does not.
    @test _step_at_precision("who", hh32, 1.0f-5, false) === 1.0f-5
    @test _step_at_precision("who", hh32, 1//100_000, false) === 1.0f-5
    @test _step_at_precision("who", hh32, Float16(1f-5), false) isa Float32
    @test _step_at_precision("who", hh64, 1.0f-5, false) === Float64(1.0f-5)   # narrower: converted up
    @test _step_at_precision("who", hh32, 1e-5, true) === 1e-5                 # the escape hatch converts nothing

    # The Float64 block is untouched: its default IS the literal it had, so nothing about its
    # arithmetic moves.
    solve_steady_state_given_env!(hh64, env; vfi_tol = _SSJ_TOL, lambda_tol = _SSJ_TOL)
    V_ss, Λ_ss = copy(V_start_buffer(hh64)), copy(Λ_end_buffer(hh64))
    reseat64() = (copyto!(V_start_buffer(hh64), V_ss); copyto!(Λ_end_buffer(hh64), Λ_ss))
    reseat64(); J_default  = compute_fake_news_ssj(hh64, env, 8; kw...)
    reseat64(); J_explicit = compute_fake_news_ssj(hh64, env, 8; kw..., h = 1e-5)
    @test J_default == J_explicit
    @test maximum(abs, J_default) > 1

    # The refusal names the precision, the step's own type and the keyword that waives it, so a
    # caller reading the message alone knows what to pass.
    msg = try
        compute_fake_news_ssj(hh32, env, 4; kw..., h = 1e-5)
        ""
    catch err
        err isa ArgumentError || rethrow()
        err.msg
    end
    @test occursin("Float32", msg) && occursin("Float64", msg) && occursin("allow_wide_step", msg)
    @test occursin("1.0f-5", msg)                       # and the step it suggests is at the precision

    # `:dual` differentiates exactly and reads no step, so a wide one there is ignored, not refused.
    @test compute_fake_news_ssj(hh32, env, 4; kw..., mode = :dual, h = 1e-5) isa Matrix{Float32}

    # The steady-state gradient takes the same step, default, refusal and escape hatch, and returns
    # at the precision on either side of it.
    @test compute_steady_state_gradient(hh32, env; inputs = (:r,))[(:r, :K_supplied)] isa Float32
    @test_throws ArgumentError compute_steady_state_gradient(hh32, env; inputs = (:r,), h = 1e-5)
    @test compute_steady_state_gradient(hh32, env; inputs = (:r,), h = 1e-5,
                                        allow_wide_step = true)[(:r, :K_supplied)] isa Float32
end

@testset "the default step's value is the measured one at each precision" begin
    # The default is a table over the precision, not a formula: `1e-5` at `Float64` and `1e-4` at
    # `Float32` are what `scaffolding/archive/roadmap/records/2026-09-24-audit-float32-fd-step-magnitude.md` measured,
    # and a precision that record does not cover gets the classical `eps(P)^(1/3)` instead. No
    # multiple of that formula gives both measured values, which is why they are written down.
    @test _default_fd_step(Float64) === 1e-5
    @test _default_fd_step(Float32) === 1.0f-4
    @test _default_fd_step(Float16) === Float16(eps(Float16)^(1/3))     # the fallback fires
    @test _default_fd_step(Float32) !== Float32(eps(Float32)^(1/3))
    @test (1e-5 / eps(Float64)^(1/3)) / (1e-4 / eps(Float32)^(1/3)) > 50

    hh64 = _ssj_aiyagari()
    hh32 = with_precision(hh64, Float32)
    env  = (; r = 0.03, w = 1.0)
    kw   = (; inputs = (:r,), outputs = (:K_supplied,))

    # Each default is constructed at its own precision, so it cannot trip the refusal it passes
    # through on the way to the difference quotient.
    @test _step_at_precision("who", hh64, _default_fd_step(hh64), false) === _default_fd_step(hh64)
    @test _step_at_precision("who", hh32, _default_fd_step(hh32), false) === _default_fd_step(hh32)

    # The measurement, on the coarsest grid of the sweep: against the `:dual` reference, which carries
    # no step, the default lands within 2e-3 relative, where `1.0f-5` pays the cancellation term
    # `eps(Float32)/h ≈ 1.2e-2` and is nearly an order worse. The margins are wide because what is
    # pinned is the order of magnitude of the step, not the fourth digit of the error.
    # One solve, re-seated before each lane, so every lane linearizes about the same base point.
    compute_fake_news_ssj(hh32, env, 4; kw..., mode = :fd)
    V_ss, Λ_ss = copy(V_start_buffer(hh32)), copy(Λ_end_buffer(hh32))
    reseat() = (copyto!(V_start_buffer(hh32), V_ss); copyto!(Λ_end_buffer(hh32), Λ_ss))

    reseat(); J_ref = compute_fake_news_ssj(hh32, env, 40; kw..., mode = :dual)
    rel_err(h) = (reseat();
                  maximum(abs, compute_fake_news_ssj(hh32, env, 40; kw..., mode = :fd, h) .- J_ref) /
                      maximum(abs, J_ref))

    err_default, err_narrow = rel_err(_default_fd_step(hh32)), rel_err(1.0f-5)
    @test err_default < 2e-3
    @test err_default < err_narrow / 4
end

@testset "compute_fake_news_matrix — the exporter behind the Jacobian" begin
    T   = 6
    hh  = _ssj_aiyagari()
    env = (; r = 0.03, w = 1.0)
    kw  = (; inputs = (:r,), outputs = (:K_supplied,), h = _SSJ_H)
    F = compute_fake_news_matrix(hh, env, T; kw...)
    J = compute_fake_news_ssj(hh, env, T; kw...)
    @test F isa Matrix{Float64} && size(F) == (T, T)
    @test J_from_F(F) ≈ J rtol = 1e-12       # two steady-state solves agree to rounding
    @test F[1, :] == J[1, :]
    @test maximum(abs, [F[t, s] - (J[t, s] - J[t - 1, s - 1]) for t in 2:T, s in 2:T]) < 1e-12

    # Several pairs keep the Dict form, keyed like the Jacobian driver.
    hh2 = _ssj_aiyagari(; moments = (; K_supplied = at_end(:wealth), income = at_end(:income)))
    Fs  = compute_fake_news_matrix(hh2, env, T; inputs = (:r, :w), outputs = (:K_supplied, :income), h = _SSJ_H)
    @test Set(keys(Fs)) == Set([(:r, :K_supplied), (:r, :income), (:w, :K_supplied), (:w, :income)])
    @test maximum(abs, Fs[(:r, :income)]) < 1e-8        # income is exogenous, so its F vanishes
    @test maximum(abs, Fs[(:w, :K_supplied)]) > 1e-3
end
