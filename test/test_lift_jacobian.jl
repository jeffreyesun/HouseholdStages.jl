using Test
using HouseholdStages
using HouseholdStages: boundaries
using ForwardDiff
using ForwardDiff: Dual, Tag

"""
Whether a lifted block's primal lane agrees with the unlifted one: finite entries to `rtol`, and
non-finite entries exactly, so a `-Inf` that moved is a failure rather than a `NaN` difference the
array-level `isapprox` would swallow.
"""
_primal_lane_agrees(a, b; rtol = 1e-12) =
    size(a) == size(b) &&
    all(isfinite(x) && isfinite(y) ? isapprox(x, y; rtol) : x === y for (x, y) in zip(a, b))

# The MixingStage fixture shared by the adjoint battery and its env-scale case.
const LIFT_MIX_LAYOUT  = GriddedLayout(:x => Discrete([1.0, 2.0, 3.0]))
const LIFT_MIX_KA      = [0.9 0.1 0.0; 0.1 0.8 0.1; 0.0 0.1 0.9]
const LIFT_MIX_KB      = [0.4 0.3 0.2; 0.4 0.4 0.4; 0.2 0.3 0.4]
const LIFT_MIX_V_END   = [4.0, 1.0, 2.0]
const LIFT_MIX_Λ_START = [0.2, 0.5, 0.3]

@testset "lift_jacobian(ProductStage) — the lift threads the factors' interiors" begin
    # The `⊕` lift goes through `with_eltype(::ProductStage)`. A CHAIN factor with a regridding
    # interior is what distinguishes threading its interiors from re-bundling it from the spec: the
    # spec-only route would force every interior boundary to the product's start layout and the
    # rectangular factor would not fit.
    l2 = GriddedLayout(:z => Discrete([0.5, 1.5]),           :group => Discrete([1]))
    l3 = GriddedLayout(:z => Discrete([0.5, 1.0, 1.5]),      :group => Discrete([1]))
    up   = MarkovStage(l2, l3; axis = :z, transition_matrix = [0.5 0.1; 0.3 0.6; 0.2 0.3])
    down = MarkovStage(l3, l2; axis = :z, transition_matrix = [0.7 0.4 0.2; 0.3 0.6 0.8])
    flat = MarkovStage(l2; axis = :z, transition_matrix = [0.7 0.4; 0.3 0.6])
    ps   = product(up ∘ down, flat; axis = :group)

    ps_d = lift_jacobian(ps; n_dual = 1)
    D    = eltype(V_start_buffer(ps_d))
    @test D <: Dual
    @test eltype(V_start_buffer(ps_d.buffer.components[1])) === D
    @test layout_size(boundaries(ps_d.buffer.components[1])[2]) == layout_size(l3)

    V_end   = fill(D(1.0, ForwardDiff.Partials((0.25,))), 2, 2)
    V_start = backward!(ps_d, V_end, NamedTuple())
    @test ForwardDiff.value.(V_start) ≈ backward!(ps, ones(2, 2), NamedTuple())
    @test all(ForwardDiff.partials.(V_start, 1) .≈ 0.25)     # column-stochastic ⇒ a uniform shift rides through
end

@testset "adjoints(ProductStage) — ⊕ is block-diagonal, duality holds, shapes follow the far layout" begin
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]), :group => Discrete([1]))
    P1 = [0.7 0.4; 0.3 0.6]
    P2 = [0.5 0.2; 0.5 0.8]
    f1 = MarkovStage(layout; axis = :z, transition_matrix = P1)
    f2 = MarkovStage(layout; axis = :z, transition_matrix = P2) ∘
         MarkovStage(layout; axis = :z, transition_matrix = P1)     # a chain factor: the adjoint recurses
    ps = product(f1, f2; axis = :group)

    V_end = randn(2, 2)
    backward!(ps, V_end, NamedTuple())                      # seat every component kernel (§8: no cold adjoint)
    backward!(f1, V_end[:, 1:1], NamedTuple())
    backward!(f2, V_end[:, 2:2], NamedTuple())

    x = randn(2, 2)                                         # start-shaped
    y = randn(2, 2)                                         # end-shaped
    dV_end   = backward_adjoint!(ps, x)
    dΛ_start = forward_adjoint!(ps, y)
    @test sum(dV_end .* y) ≈ sum(x .* dΛ_start) atol = 1e-12

    # Block-diagonal: each slice is the factor's own adjoint, with no cross-block term.
    @test dV_end[:, 1:1]   ≈ backward_adjoint!(f1, x[:, 1:1]) atol = 1e-12
    @test dV_end[:, 2:2]   ≈ backward_adjoint!(f2, x[:, 2:2]) atol = 1e-12
    @test dΛ_start[:, 1:1] ≈ forward_adjoint!(f1, y[:, 1:1])  atol = 1e-12
    @test dΛ_start[:, 2:2] ≈ forward_adjoint!(f2, y[:, 2:2])  atol = 1e-12

    # The adjoints return a cotangent; they do not disturb the seated primal state of the product, a
    # leaf or a chain. Directions no earlier call took, so none could have written what they would.
    for s in (ps, f1, f2)
        V_s, Λ_s = copy(V_start_buffer(s)), copy(Λ_end_buffer(s))
        backward_adjoint!(s, V_s .+ 1); forward_adjoint!(s, Λ_s .+ 1)
        @test (V_s, Λ_s) == (V_start_buffer(s), Λ_end_buffer(s))
    end

    # The driver's Step 2 on a ⊕ block, against the dense propagator: `ℰ_t = (Kᵀ)^{t−1} ℰ₀` with
    # `Kᵀ` block-diagonal — `P1·` on f1's slice, `P2·P1·` on the chain factor's (its components'
    # `Kᵀ` in reverse order). A blend of the blocks, or a K/Kᵀ swap, moves these numbers.
    Kᵀ(e) = hcat(P1' * e[:, 1], P2' * (P1' * e[:, 2]))
    ℰ     = expectation_vectors(ps, cell -> cell.z, 3)
    @test length(ℰ) == 3
    @test ℰ[1] == [0.5 0.5; 1.5 1.5]
    @test ℰ[2] ≈ Kᵀ(ℰ[1])     atol = 1e-12
    @test ℰ[3] ≈ Kᵀ(Kᵀ(ℰ[1])) atol = 1e-12

    # A RECTANGULAR product. Both adjoints allocate their output at the FAR layout, so a 2 → 3
    # factor is sized right in each direction — the property a square fixture cannot see.
    l2 = GriddedLayout(:z => Discrete([0.5, 1.5]),      :group => Discrete([1]))
    l3 = GriddedLayout(:z => Discrete([0.5, 1.0, 1.5]), :group => Discrete([1]))
    R1 = [0.5 0.1; 0.3 0.6; 0.2 0.3]
    R2 = [0.2 0.4; 0.5 0.4; 0.3 0.2]
    rp = product(MarkovStage(l2, l3; axis = :z, transition_matrix = R1),
                 MarkovStage(l2, l3; axis = :z, transition_matrix = R2); axis = :group)
    backward!(rp, randn(3, 2), NamedTuple())            # seat every component kernel (§8)

    xr = randn(2, 2)                                    # start-shaped
    yr = randn(3, 2)                                    # end-shaped
    dV_end_r   = backward_adjoint!(rp, xr)              # K·  : start → end
    dΛ_start_r = forward_adjoint!(rp, yr)               # Kᵀ· : end → start
    @test size(dV_end_r)   == layout_size(end_layout(rp))
    @test size(dΛ_start_r) == layout_size(start_layout(rp))
    @test sum(dV_end_r .* yr) ≈ sum(xr .* dΛ_start_r)        atol = 1e-12
    @test dV_end_r   ≈ hcat(R1  * xr[:, 1], R2  * xr[:, 2])  atol = 1e-12
    @test dΛ_start_r ≈ hcat(R1' * yr[:, 1], R2' * yr[:, 2])  atol = 1e-12
end

@testset "expectation_vectors(chain over ⊕) — the shape a driver presents" begin
    # Moments attach at chain end, so the drivers are `ChainStage`-keyed and a `⊕` block reaches
    # Step 2 only from inside a chain. `replicate_across` is the OLG member of that class — `N`
    # independent rebuilds of one factor, joined by `⊕`. The moment reads the product axis, so the
    # blocks carry distinct data and a blend across them would move the numbers.
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]), :group => Discrete([1]))
    P      = [0.7 0.4; 0.3 0.6]
    ages   = replicate_across(MarkovStage(layout; axis = :z, transition_matrix = P), :group, 3)
    chain  = IdentityStage(start_layout(ages)) ∘ ages

    backward!(chain, randn(2, 3), NamedTuple())         # seat every component kernel (§8)
    x = randn(2, 3); y = randn(2, 3)
    @test sum(backward_adjoint!(chain, x) .* y) ≈ sum(x .* forward_adjoint!(chain, y)) atol = 1e-12

    ℰ = expectation_vectors(chain, cell -> cell.z * cell.group, 3)
    @test length(ℰ) == 3
    @test ℰ[1] == [0.5 1.0 1.5; 1.5 3.0 4.5]
    @test ℰ[2] ≈ P' * ℰ[1]       atol = 1e-12
    @test ℰ[3] ≈ P' * (P' * ℰ[1]) atol = 1e-12
end

@testset "adjoints(MixingKernel) — the mixture is a K/Kᵀ pair" begin
    mk() = MixingStage(LIFT_MIX_LAYOUT; axis = :x, K_A = LIFT_MIX_KA, K_B = LIFT_MIX_KB,
                       cost_scale = inv(2.0))
    mix  = mk()
    # `V_end` is chosen so θ* lands INTERIOR at two of the three cells (0.44, 0, 0.16): a corner
    # policy routes every cell through one kernel outright and would leave the blend untested.
    backward!(mix, [1.0, 0.4, 0.8], NamedTuple())           # seat θ* (§8: no cold adjoint)
    θ = copy(persisted(mix).θstar)
    @test count(t -> 0 < t < 1, θ) == 2

    x = randn(3); y = randn(3)
    dV_end   = backward_adjoint!(mix, x)
    dΛ_start = forward_adjoint!(mix, y)
    @test sum(dV_end .* y) ≈ sum(x .* dΛ_start) atol = 1e-12

    # Against the closed form: K_θ = KA·D_θ + KB·D_{1−θ} (the stored kernels are the user's K).
    @test dV_end   ≈ LIFT_MIX_KA * (θ .* x) + LIFT_MIX_KB * ((1 .- θ) .* x) atol = 1e-12
    @test dΛ_start ≈ θ .* (LIFT_MIX_KA' * y) + (1 .- θ) .* (LIFT_MIX_KB' * y)   atol = 1e-12
    @test dV_end   ≈ forward!(mix, x) atol = 1e-12          # backward_adjoint! IS the primal push

    # Step 2 through the mixture: `ℰ_t = (K_θᵀ)^{t−1} ℰ₀` against the closed form, so a wrong `Kᵀ`
    # moves the numbers rather than merely staying finite.
    Kᵀ_mix(e) = θ .* (LIFT_MIX_KA' * e) + (1 .- θ) .* (LIFT_MIX_KB' * e)
    ℰ_mix    = expectation_vectors(mix, cell -> cell.x, 3)
    @test ℰ_mix[1] == [1.0, 2.0, 3.0]
    @test ℰ_mix[2] ≈ Kᵀ_mix(ℰ_mix[1])            atol = 1e-12
    @test ℰ_mix[3] ≈ Kᵀ_mix(Kᵀ_mix(ℰ_mix[1]))    atol = 1e-12

    # SearchMatchingStage is MarkovStage ∘ MixingStage, so it rides the chain adjoint.
    lay = GriddedLayout(:x => Discrete([0.5, 1.0, 2.0]), :emp => Discrete([:unemp, :emp]))
    sm  = SearchMatchingStage(lay; separation = 0.1, effort_cost_scale = 0.5,
                              matching_efficiency = 0.5, tightness = 1.5)
    backward!(sm, [1.0 4.0; 0.5 3.0; 2.0 6.0], NamedTuple())
    xs = randn(3, 2); ys = randn(3, 2)
    @test sum(backward_adjoint!(sm, xs) .* ys) ≈ sum(xs .* forward_adjoint!(sm, ys)) atol = 1e-12
    ℰ = expectation_vectors(sm, cell -> cell.x, 3)
    @test length(ℰ) == 3
    @test all(e -> all(isfinite, e), ℰ)
end

@testset "with_eltype — buffer eltype changes; static fields shared" begin
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]))
    P = [0.7 0.3; 0.3 0.7]
    s = MarkovStage(layout; axis = :z, transition_matrix = P)
    D = ForwardDiff.Dual{Nothing, Float64, 1}
    s_d = with_eltype(s, D)
    @test eltype(s_d.scratch.V_start) === D
    @test eltype(s_d.scratch.Λ_end)   === D
    @test s_d.spec.transition_matrix.payload === P   # static field shared
    @test start_layout(s_d)   === start_layout(s)
    @test s_d.spec.axis       === s.spec.axis
end

@testset "lift_jacobian(MarkovStage) — Dual flows through backward correctly" begin
    # MarkovStage is V_θ-independent, so the Jacobian of V_in wrt V_end is exactly P, transposed in
    # the Markov-rows-are-conditioning convention.
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]))
    P = [0.7 0.3; 0.3 0.7]
    s = MarkovStage(layout; axis = :z, transition_matrix = P)
    s_d = lift_jacobian(s; n_dual = 1)

    # V_end carries a tangent ξ = e_1 = (1, 0) along the z axis.
    D = eltype(s_d.scratch.V_start)
    V_end = D[
        D(0.0, ForwardDiff.Partials((1.0,))),
        D(0.0, ForwardDiff.Partials((0.0,))),
    ]
    V_start = backward!(s_d, V_end, NamedTuple())
    # Rows are the conditioning state, so V_start[i] = Σ_j P[i,j]·V_end[j] and the seeded partial is
    # dV_start/dV_end[1] = column 1 of P = [P[1,1], P[2,1]] = [0.7, 0.3].
    @test ForwardDiff.partials(V_start[1])[1] ≈ P[1, 1] atol = 1e-12
    @test ForwardDiff.partials(V_start[2])[1] ≈ P[2, 1] atol = 1e-12
    @test ForwardDiff.value(V_start[1]) ≈ 0.0 atol = 1e-12
    @test ForwardDiff.value(V_start[2]) ≈ 0.0 atol = 1e-12
end

@testset "lift_jacobian(3-stage chain) — ∂K_supplied/∂r matches finite diffs" begin
    # Forward-mode AD through the canonical L03/L04 decomposition `IncomeShock ∘ IncomeReceipt ∘
    # ConsumptionSavingsStage`, on `K_supplied(r, w) = Σ Λ_end · wealth` at a fixed `V_terminal` and
    # `Λ_init`.

    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0]),
        :income => Discrete([0.5, 1.5]),
    )
    P = [0.7 0.3; 0.3 0.7]
    shock   = MarkovStage(layout; axis = :income, transition_matrix = P)
    receipt = WealthChangeStage(layout;
        wealth_post  = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income,
        axis         = :wealth,
    )
    saves = ConsumptionSavingsStage(layout;
        β            = 0.96,
        utility      = (; c, env) -> log(c),
        axis         = :wealth,
    )
    chain = shock ∘ receipt ∘ saves

    function K_supplied(chain_use, r::T, w::T) where {T<:Real}
        # Smooth, non-degenerate V_terminal to avoid argmax kinks near
        # the tangent direction.
        dims = layout_size(layout)
        V_term = T.([0.1 * w_i + 0.05 * y_j for w_i in 1:dims[1], y_j in 1:dims[2]])
        Λ_init = ones(T, dims...) ./ prod(dims)
        backward!(chain_use, V_term, (r = r, w = w))
        Λ_end = forward!(chain_use, Λ_init)
        wealth_grid = T.([0.0, 1.0, 2.0, 3.0])
        s = zero(T)
        for w_i in 1:dims[1], y_j in 1:dims[2]
            s += Λ_end[w_i, y_j] * wealth_grid[w_i]
        end
        return s
    end

    r0, w0 = 0.04, 1.2
    # AD path.
    chain_dual = lift_jacobian(chain; n_dual = 1)
    D = eltype(V_start_buffer(chain_dual.buffer.stages[1]))
    r_dual = D(r0, ForwardDiff.Partials((1.0,)))
    w_dual = D(w0, ForwardDiff.Partials((0.0,)))
    K_dual = K_supplied(chain_dual, r_dual, w_dual)
    dKdr_ad = ForwardDiff.partials(K_dual)[1]
    K_primal_ad = ForwardDiff.value(K_dual)

    # Finite-difference path on the Float64 chain.
    h = 1e-6
    K_plus  = K_supplied(chain, r0 + h, w0)
    K_minus = K_supplied(chain, r0 - h, w0)
    K_primal_fd = K_supplied(chain, r0, w0)
    dKdr_fd = (K_plus - K_minus) / (2h)

    @test K_primal_ad ≈ K_primal_fd atol = 1e-10
    @test dKdr_ad ≈ dKdr_fd rtol = 1e-4
end

@testset "adjoints(LogitChoiceStage, FromEnv cost) — match static-matrix VJP" begin
    # The lift adjoints size `n` from the layout (`_logit_n`), not from `spec.cost_matrix`: an
    # env-supplied cost is a `FromEnv` marker, which has no `size`. The same stage built both ways —
    # static matrix and `FromEnv(:C)` — must give the identical VJP at the same evaluated point.
    layout = GriddedLayout(:loc => Discrete([1, 2, 3]))
    C      = [0.0 0.4 0.7; 0.4 0.0 0.3; 0.7 0.3 0.0]
    ε      = 0.5

    static = LogitChoiceStage(layout; axis = :loc, cost_matrix = C, ε = ε)
    envcost = MigrationStage(layout; axis = :loc,
                             migration_cost = FromEnv(:C), ε = ε)
    env = (C = C,)

    V_end   = randn(3)
    Λ_start = abs.(randn(3)); Λ_start ./= sum(Λ_start)

    # Evaluate both primals at the same point (env populates the FromEnv kernel).
    backward!(static,  V_end, NamedTuple())
    backward!(envcost, V_end, env)
    forward!(static,  Λ_start)
    forward!(envcost, Λ_start)

    dV_in  = randn(3)
    dΛ_end = randn(3)

    # (i) The FromEnv adjoints run at all — nothing asks the marker for a `size`.
    dV_out_env   = backward_adjoint!(envcost, dV_in)
    dΛ_start_env = forward_adjoint!(envcost, dΛ_end)

    # (ii) They must equal the static-matrix adjoints exactly (same kernel point).
    dV_out_static   = backward_adjoint!(static, dV_in)
    dΛ_start_static = forward_adjoint!(static, dΛ_end)
    @test dV_out_env   ≈ dV_out_static   atol = 1e-12
    @test dΛ_start_env ≈ dΛ_start_static atol = 1e-12

    # And the forward adjoint satisfies the duality identity on the env stage.
    Λ_end_env = copy(forward!(envcost, Λ_start))
    @test sum(Λ_end_env .* dΛ_end) ≈ sum(Λ_start .* dΛ_start_env) atol = 1e-12
end

# The stage-level adjoint verbs, over the shared registry (stage_cases.jl) plus the three classes it
# does not carry. Both identities are stated at a point the two sweeps have already seated:
#
#     forward    ⟨forward!(Λ_start), dΛ_end⟩  = ⟨Λ_start, forward_adjoint!(dΛ_end)⟩
#     backward   ⟨backward!(V_end), dV_start⟩ = ⟨V_end, backward_adjoint!(dV_start)⟩
#
# The backward identity carries no flow-payoff term, so it runs on the cases whose `backward!` is
# `V ↦ KᵀV` and nothing else. The optimizing and utility-bearing stages add an `r` — a reward, an
# entropy, an adjustment cost — whose decomposition their own files state (test_discrete_choice.jl
# for the two choice families, test_utility_stage.jl for the pointwise one). `EntryStage` sits out
# the forward identity for the mirror reason: its `forward!` is affine, `Λ ↦ Λ + g`.

module LiftAdjointTests

using Test
using HouseholdStages
using Main: LIFT_MIX_LAYOUT, LIFT_MIX_KA, LIFT_MIX_KB, LIFT_MIX_V_END, LIFT_MIX_Λ_START

include("stage_cases.jl")

"IdentityStage — the pass-through adjoints; not a `stage_cases.jl` member."
function build_identity()
    layout = GriddedLayout(:z => Discrete([0.5, 1.5]))
    (IdentityStage(layout), [1.0, 2.0], [0.4, 0.6], NamedTuple())
end

"""
ForgetfulSumStage — the rectangular case: `:t` is resized to 1, so the two adjoints carry their
probes between differently shaped spaces.
"""
function build_forgetful_sum()
    layout = GriddedLayout(:w => GriddedContinuous([1.0, 2.0, 3.0]), :t => Discrete([:a, :b]))
    Λ      = [0.10 0.20; 0.15 0.25; 0.05 0.25]
    (ForgetfulSumStage(layout; axis = :t), reshape([1.0, -0.5, 2.0], 3, 1), Λ, NamedTuple())
end

"ConsumptionSavingsStage — a derived chain whose forward runs off the seated savings policy."
function build_consumption_savings()
    layout = GriddedLayout(:wealth => GriddedContinuous([1.0, 2.0]), :y => Discrete([1.0]))
    stage  = ConsumptionSavingsStage(layout; β = 0.95, axis = :wealth,
                                     utility = (; c, env) -> log(c))
    (stage, zeros(2, 1), reshape([0.4, 0.6], 2, 1), NamedTuple())
end

"MixingStage with an env-carried cost_scale — the adjoint identities at a resolved scale."
function build_mixing_env_scale()
    stage = MixingStage(LIFT_MIX_LAYOUT; axis = :x, K_A = LIFT_MIX_KA, K_B = LIFT_MIX_KB,
                        cost_scale = FromEnv(:λ))
    (stage, copy(LIFT_MIX_V_END), copy(LIFT_MIX_Λ_START), (; λ = 0.5))
end

const ADJOINT_CASES = vcat(CASES, [
    ("IdentityStage",           build_identity),
    ("ForgetfulSumStage",       build_forgetful_sum),
    ("ConsumptionSavingsStage", build_consumption_savings),
    ("MixingStage (env scale)", build_mixing_env_scale),
])

const LINEAR_BACKWARD = Set(["MarkovStage", "MarkovStage (marginalizing)",
                             "DeterministicContinuousStage", "EntryStage",
                             "EntryStage (FromEnv array)", "TimeDiscountingStage",
                             "ChainStage", "ProductStage", "MarkovStage (with_moments)",
                             "IdentityStage", "ForgetfulSumStage"])
const AFFINE_FORWARD = Set(["EntryStage", "EntryStage (FromEnv array)"])
# The backward of every other case carries a flow payoff, so its identity needs `r`; each such
# stage's own file states that decomposition.
const PAYOFF_BACKWARD = Set(["LogitChoiceStage", "ArgmaxStage", "ContinuousArgmaxStage",
                             "UtilityStage", "UtilityStage (FromEnv array)", "MixingStage",
                             "MixingStage (sourced)", "MixingStage (env scale)",
                             "MeanPreservingSpreadStage",
                             "MeanPreservingSpreadStage (cell cost_scale)",
                             "GaussianLoadingStage",
                             "GaussianLoadingStage (cell cost_scale)",
                             "ConsumptionSavingsStage"])

"A deterministic, sign-varying covector of the given shape."
_probe(shape) = reshape([sinpi(0.37i) + 0.5 * cospi(0.11i) for i in 1:prod(shape)], shape)

@testset "adjoints — the dot-product identities, over every registry case" begin
    @test Set(first.(ADJOINT_CASES)) == LINEAR_BACKWARD ∪ PAYOFF_BACKWARD   # no case is silently unchecked
    @test isempty(LINEAR_BACKWARD ∩ PAYOFF_BACKWARD)
    for (name, build) in ADJOINT_CASES
        @testset "$name" begin
            stage, V_end, Λ_start, env = build()
            V_start = copy(backward!(stage, V_end, env))   # seats K before forward! (§9 contract)
            Λ_end   = copy(forward!(stage, Λ_start))

            if !(name in AFFINE_FORWARD)
                dΛ_end   = _probe(size(Λ_end))
                dΛ_start = forward_adjoint!(stage, dΛ_end)
                @test sum(Λ_end .* dΛ_end) ≈ sum(Λ_start .* dΛ_start) atol = 1e-12
            end

            if name in LINEAR_BACKWARD
                dV_start = _probe(size(V_start))
                dV_end   = backward_adjoint!(stage, dV_start)
                @test sum(V_start .* dV_start) ≈ sum(V_end .* dV_end) atol = 1e-12
            end
        end
    end
end

end # module

@testset "lift_jacobian(menu-bearing stage) — the menu survives with_eltype" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([1.0, 2.0, 3.0]),
        :income => Discrete([0.5, 1.5]),
    )
    P = [0.5 0.5; 0.5 0.5]
    shock = MarkovStage(layout; axis = :income, transition_matrix = P)
    mc = moments_at_end(shock; K = :wealth)
    mc_d = lift_jacobian(mc; n_dual = 1)

    @test mc_d isa MarkovStage
    @test moment_names(mc_d) === (:K,)                          # menu preserved through with_eltype
    @test eltype(mc_d.spec.transition_matrix.payload) === Float64  # transition stays Float64
    @test eltype(V_start_buffer(mc_d)) !== Float64               # buffer is Dual
end

@testset "Dual-eltype sweeps run and match the primal on a -Inf-masked chain" begin
    # WP1's sentinel/comparison contract, on the stock `-Inf`-masked consumption-savings chain: the
    # wealth-0 row is infeasible at every choice, so the sentinel reaches the node walk and the
    # `LotteryGatherOp` guard on every sweep. Feasibility is read at the primal, values stay live.
    #
    # A FIXED number of sweeps, not a solve. The fixed-point solvers refuse a Dual iterate, because
    # a loop whose trip count is chosen by a primal comparison is not a thing forward-mode AD can
    # differentiate. A fixed sweep count is a finite recursion and is exactly what AD handles.
    nw     = 40
    wgrid  = collect(range(0.0, 10.0; length = nw))
    layout = GriddedLayout(
        :wealth => GriddedContinuous(wgrid),
        :income => Discrete([0.5, 1.5]),
    )
    P = [0.7 0.3; 0.3 0.7]
    build() =
        MarkovStage(layout; axis = :income, transition_matrix = P) ∘
        WealthChangeStage(layout;
            wealth_post = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income,
            axis        = :wealth) ∘
        ConsumptionSavingsStage(layout; β = 0.96, utility = (; c, env) -> log(c), axis = :wealth)

    NSWEEP = 400                       # β = 0.96 ⇒ 0.96^400 ≈ 1e-7 of the initial gap
    sweep(ch, env, V0) = (V = V0; for _ in 1:NSWEEP; V = copy(backward!(ch, V, env)); end; V)

    r0, w0  = 0.04, 1.2
    chain_p = build()
    V_p     = sweep(chain_p, (r = r0, w = w0), zero(V_start_buffer(chain_p)))

    chain_d = lift_jacobian(build(); n_dual = 1)
    D       = eltype(V_start_buffer(chain_d.buffer.stages[1]))
    V_d     = sweep(chain_d, (r = D(r0, ForwardDiff.Partials((1.0,))),
                              w = D(w0, ForwardDiff.Partials((0.0,)))),
                    zero(V_start_buffer(chain_d)))

    # The lift leaves the primal lane alone. Finite entries agree to `rtol`, and the masked ones
    # agree exactly: a `-Inf` cell is `-Inf` on both lanes or the mask itself moved. The bar is not
    # bit-equality, because the Dual and primal lanes are separate code paths whose FMA contraction
    # the compiler is free to choose differently — that choice is codegen, not the lift, and `rtol`
    # here is four orders tighter than anything a real divergence in the lift would produce.
    @test _primal_lane_agrees(ForwardDiff.value.(V_d), V_p)
    # The seated policy is the forward map. It is the node walk's output, and the walk's comparison
    # is where a live tangent on the infeasible row would otherwise select a different node.
    @test _primal_lane_agrees(ForwardDiff.value.(persisted(chain_d.buffer.stages[3]).destinations),
                              persisted(chain_p.buffer.stages[3]).destinations)

    # ∂V/∂r after the same fixed number of sweeps, against a central difference of the SAME finite
    # recursion — an object AD reproduces exactly, where the fixed point's derivative would not be.
    dVdr = [ForwardDiff.partials(v, 1) for v in V_d]
    @test all(isfinite, dVdr)
    h  = 1e-6
    fp = build(); fm = build()
    fd = (sweep(fp, (r = r0 + h, w = w0), zero(V_start_buffer(fp))) .-
          sweep(fm, (r = r0 - h, w = w0), zero(V_start_buffer(fm)))) ./ (2h)
    k  = argmax(abs.(dVdr))
    @test dVdr[k] ≈ fd[k] rtol = 1e-6
end

# An axis-class spec that declares no `tangent_grade`, and one that lacks the `axis` field the class
# promises: the first is refused at its first construction, the second at its `@definestage`.
struct UngradedAxisSpec <: HouseholdStages.AbstractAxisStageSpec
    axis :: Symbol
end
HouseholdStages.@definestage UngradedAxisStage UngradedAxisSpec
struct AxislessAxisSpec <: HouseholdStages.AbstractAxisStageSpec
    naxis :: Symbol
end

@testset "tangent_grade — an axis spec must declare its grade; a pointwise spec is :exact" begin
    lay = GriddedLayout(:k => GriddedContinuous([0.0, 1.0, 2.0]))
    @test_throws MethodError UngradedAxisStage(UngradedAxisSpec(:k), lay, lay)
    @test_throws ErrorException @eval HouseholdStages.@definestage AxislessAxisStage AxislessAxisSpec
    @test tangent_grade(IdentityStage(lay)) === :exact
    @test tangent_grade(UtilityStage(lay; utility = 1.0)) === :exact
    @test tangent_grade(EntryStage(lay; entry = 0.1)) === :exact
    @test tangent_grade(MarkovStage(lay; axis = :k, transition_matrix = fill(1/3, 3, 3))) === :exact
end

@testset "tangent_grade — a hard-argmax rebuild is REFUSED at the Dual eltype, not silently zeroed" begin
    g   = [0.0, 1.0, 2.0, 3.0]
    lay = GriddedLayout(:k => GriddedContinuous(g))
    rew = (; env) -> [ g[b] * (1 + env.r) - g[a] > 0 ? log(g[b] * (1 + env.r) - g[a]) : -Inf
                       for a in 1:4, b in 1:4 ]
    argmax_stage() = ArgmaxStage(lay; reward = rew, axis = :k)
    smooth()       = TimeDiscountingStage(lay; β = 0.96)

    # The grade is the declaration, and it aggregates worst-over-components through `∘` and `⊕`.
    @test tangent_grade(argmax_stage()) === :wrong_object
    @test tangent_grade(smooth()) === :exact
    @test tangent_grade(ContinuousArgmaxStage(lay; reward = rew, axis = :k)) === :exact_ae
    @test tangent_grade(smooth() ∘ argmax_stage()) === :wrong_object
    @test tangent_grade(smooth() ∘ ContinuousArgmaxStage(lay; reward = rew, axis = :k)) === :exact_ae
    @test tangent_grade(smooth() ∘ IdentityStage(lay)) === :exact

    lay_g = GriddedLayout(:k => GriddedContinuous(g), :group => Discrete([1]))
    prod  = product(ArgmaxStage(lay_g; reward = rew, axis = :k),
                    TimeDiscountingStage(lay_g; β = 0.96); axis = :group)
    @test tangent_grade(prod) === :wrong_object

    # One guard at the allocating constructor covers every route to a Dual-eltype primitive: a
    # chain rebuild, a bare stage rebuild, a product component. Float64 rebuilds are untouched.
    @test_throws ErrorException lift_jacobian(smooth() ∘ argmax_stage(); n_dual = 1)
    @test_throws ErrorException with_eltype(argmax_stage(), ForwardDiff.Dual{Nothing, Float64, 1})
    @test_throws ErrorException lift_jacobian(prod; n_dual = 1)
    @test with_eltype(argmax_stage(), Float64) isa ArgmaxStage
    @test lift_jacobian(smooth() ∘ IdentityStage(lay); n_dual = 1) isa ChainStage
end

@testset "Dual lottery gather — the -Inf mask is a primal fact" begin
    # `WealthChangeStage` gathers the constraint stage's `V_start`, whose masked cells are `-Inf` in
    # the value lane and carry a LIVE tangent: the mask is a Float64 `-Inf` added by a `UtilityStage`
    # to a live `V_end`, so it arrives as `Dual(-Inf, ṗ)`. Testing that against `-Inf` on the live
    # value misses it, and the `(V[hi] - V[lo])` slope then makes `Inf - Inf`.
    nw    = 12
    wgrid = collect(range(0.0, 5.0; length = nw))
    lay   = GriddedLayout(:wealth => GriddedContinuous(wgrid))
    build() =
        WealthChangeStage(lay;
            wealth_post = (; wealth, env) -> (1 + env.r) * wealth + 0.3,
            axis        = :wealth) ∘
        BorrowingConstraintStage(lay; infeasible = (; wealth) -> wealth < 1.0)

    V_end_p = [0.5 + 0.1 * i for i in 1:nw]
    V_p     = copy(backward!(build(), V_end_p, (r = 0.04,)))

    chain_d = lift_jacobian(build(); n_dual = 1)
    D       = eltype(V_start_buffer(chain_d.buffer.stages[1]))
    V_end_d = [D(v, ForwardDiff.Partials((1.0 + 0.2 * v,))) for v in V_end_p]
    V_d     = copy(backward!(chain_d, V_end_d, (r = D(0.04, ForwardDiff.Partials((1.0,))),)))

    @test any(==(-Inf), V_p)                                   # the mask does reach the interpolation
    @test ForwardDiff.value.(V_d) == V_p                       # bitwise on the primal lane
    @test !any(isnan, ForwardDiff.partials.(V_d, 1))
end

@testset "Dual _brute_smallaxis! — the -Inf continuation is a primal fact" begin
    # The asymmetry that makes this reachable only one way: the fused scan prunes `-Inf` REWARDS
    # before the comparison (`isfinite(uas) || continue`), so the best-so-far test sees a sentinel
    # only through `V_end`. Origin row `i = 1` is infeasible at every choice with a distinct live
    # tangent on each, so a comparison on the live value would seat the largest tangent's choice.
    # The call is direct: a Dual-eltype `ArgmaxStage` is refused at construction (`tangent_grade`),
    # so this is the one route by which a `Dual` reaches the walk's sentinel comparisons.
    pre, n_start, n_end = 2, 2, 3
    u  = [0.1 * a + 0.01 * s for a in 1:n_end, s in 1:n_start]  # all finite: nothing is pruned
    Ve = [-Inf -Inf -Inf; 1.5 2.5 0.5]
    ps = [ 3.0  9.0  5.0; 0.0 0.0 0.0]

    V_f, P_f = fill(0.0, pre, n_start), fill(0, pre, n_start)
    HouseholdStages._brute_smallaxis!(vec(V_f), vec(P_f), vec(Ve), u, pre, n_start, n_end)

    D        = Dual{Nothing, Float64, 1}                        # a direct call: no lift, no default tag
    Ve_d     = [D(Ve[i, a], ForwardDiff.Partials((ps[i, a],))) for i in 1:pre, a in 1:n_end]
    V_d, P_d = fill(zero(D), pre, n_start), fill(0, pre, n_start)
    HouseholdStages._brute_smallaxis!(vec(V_d), vec(P_d), vec(Ve_d), u, pre, n_start, n_end)

    @test P_d == P_f
    @test ForwardDiff.value.(V_d) == V_f                       # bitwise, `-Inf` rows included
    @test all(iszero, ForwardDiff.partials.(V_d, 1))
end
