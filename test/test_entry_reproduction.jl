using Test
using HouseholdStages
using ForwardDiff

# EntryStage (forward source Λ_end = Λ + g, V identity) and the measure-half derived stage
# ReproductionStage (Λ_end = s·Λ). Both grow/shrink Λ — mass is NOT conserved by design.

@testset "EntryStage — scalar uniform inflow grows Λ; V passes through" begin
    layout = GriddedLayout(:x => Discrete([1, 2, 3]))
    stage = EntryStage(layout; entry = 0.1)

    V_end = [4.0, 1.0, 2.0]
    @test backward!(stage, V_end, nothing) == V_end          # backward identity (incumbents' V unchanged)

    Λ_start = [0.2, 0.5, 0.3]
    Λ_end = forward!(stage, Λ_start)
    @test Λ_end ≈ Λ_start .+ 0.1
    @test sum(Λ_end) ≈ sum(Λ_start) + 3 * 0.1                # mass GREW by Σg
end

@testset "EntryStage — targeted inflow via array / FromEnv / closure fields" begin
    layout = GriddedLayout(:x => Discrete([1, 2, 3]))
    Λ = [0.2, 0.5, 0.3]

    arr = EntryStage(layout; entry = [0.1, 0.2, 0.3])        # layout-shaped targeted inflow
    backward!(arr, zeros(3), nothing)
    @test forward!(arr, Λ) ≈ Λ .+ [0.1, 0.2, 0.3]

    fe = EntryStage(layout; entry = FromEnv(:g))             # entry field lives in env
    @test effective_env_slice(fe) == (:g,)
    backward!(fe, zeros(3), (g = [0.05, 0.05, 0.9],))
    @test forward!(fe, Λ) ≈ Λ .+ [0.05, 0.05, 0.9]

    cl = EntryStage(layout; entry = (; x) -> x == 1 ? 1.0 : 0.0)  # newborns enter cell 1
    backward!(cl, zeros(3), nothing)
    @test forward!(cl, Λ) ≈ Λ .+ [1.0, 0.0, 0.0]
end

@testset "EntryStage — adjoints are the identity (source constant in Λ; backward = I)" begin
    layout = GriddedLayout(:x => Discrete([1, 2, 3]))
    stage = EntryStage(layout; entry = 0.3)
    backward!(stage, zeros(3), nothing)
    dV, dΛ = randn(3), randn(3)
    @test backward_adjoint!(stage, dV) == dV
    @test forward_adjoint!(stage, dΛ) == dΛ
    # ⟨Kᵀ dΛ, dV⟩ = ⟨dΛ, K dV⟩ with both K = I.
    @test sum(forward_adjoint!(stage, dΛ) .* dV) ≈ sum(dΛ .* backward_adjoint!(stage, dV))
end

@testset "EntryStage — AD through a FromEnv scalar source (Dual mass)" begin
    layout = GriddedLayout(:x => Discrete([1, 2, 3]))
    stage = lift_jacobian(EntryStage(layout; entry = FromEnv(:m)); n_dual = 1)
    D = eltype(Λ_end_buffer(stage))
    md = D(0.2, ForwardDiff.Partials((1.0,)))
    backward!(stage, zeros(3), (m = md,))
    out = forward!(stage, [0.1, 0.1, 0.1])
    @test sum(ForwardDiff.partials(o)[1] for o in out) ≈ 3.0   # d/dm Σ(Λ + m) = n_cells = 3
end

@testset "EntryStage — in a chain, the source sustains a stationary cross-section" begin
    # Mortality + replacement: without the entry source a sub-stochastic block collapses to Λ ≡ 0.
    # The attrition can be either stage that scales the mass down — ReproductionStage's growth
    # factor, or the survival leg of ExogenousExit, which carries a trailing `:exiting` axis — and
    # the source sustains a nonzero stationary cross-section against both.
    ys = [1, 2]; P = [0.7 0.3; 0.3 0.7]
    s = 0.96
    attritions = (
        ("ReproductionStage", GriddedLayout(:income => Discrete(ys)),
         l -> ReproductionStage(l; s = s)),                                  # attrition: Λ *= s
        ("ExogenousExit", GriddedLayout(:income => Discrete(ys), :exiting => Discrete([0])),
         l -> ExogenousExit(l; survival = s, bequest = 0.0)),
    )
    for (name, layout, death_of) in attritions
        @testset "$name" begin
            shock = MarkovStage(layout; axis = :income, transition_matrix = P)
            birth = EntryStage(layout; entry = (1 - s) / 2)   # replacement inflow ⇒ mass ≈ 1
            hh = moments_at_end(shock ∘ death_of(layout) ∘ birth; pop = 1.0)

            res = solve_steady_state_given_env!(hh, NamedTuple())
            @test all(res.Λ .> 0)                             # nonzero everywhere (no collapse)
            @test isapprox(sum(res.Λ), 1.0; atol = 1e-4)      # replacement keeps total mass ≈ 1
            @test all(isfinite, res.V)
        end
    end
end

# The same source against the other attrition leg, read at the sweeps rather than the fixed point:
# `ExogenousExit` is the survival-weighted death COMPOSITE (forward Λ_end = s·Λ, backward
# V_start = s·V_end + (1−s)·b), and composed with the source it runs forward `s·Λ + M·g` and backward
# `s·V + (1−s)b`. The two sweeps are NOT an adjoint pair here: the source has no backward effect and
# the bequest no forward effect. Exit declares the `:exiting` axis at size 1, so the whole block
# carries a trailing singleton axis (household axes × 1).
@testset "ExogenousExit ∘ EntryStage — forward source & survival-weighted backward" begin
    exit_layout(pairs...) = GriddedLayout(pairs..., :exiting => Discrete([0]))
    col(v) = reshape(collect(float.(v)), length(v), 1)

    layout = exit_layout(:x => Discrete([1, 2, 3]))
    g = col([0.5, 0.3, 0.2]); s = 0.9; M = 0.1
    # `exit ∘ entry`: forward applies the left stage first, so survivors are scaled by s, THEN the
    # unscaled entry source M·g is added.
    exit  = ExogenousExit(layout; survival = s, bequest = 0.0)
    entry = EntryStage(layout; entry = M .* g)
    hh    = exit ∘ entry

    V_end = col([4.0, 1.0, 2.0])
    @test backward!(hh, V_end, NamedTuple()) ≈ s .* V_end             # entry is identity on V; exit ⇒ s·V (b=0)

    Λ_start = col([0.2, 0.5, 0.3])
    @test forward!(hh, Λ_start) ≈ s .* Λ_start .+ M .* g              # survival of incumbents + entry source
end

@testset "ReproductionStage — Λ_end = s·Λ (growth / attrition), V identity" begin
    layout = GriddedLayout(:x => Discrete([1, 2, 3]))
    Λ = [0.2, 0.5, 0.3]

    grow = ReproductionStage(layout; s = 1.1)
    @test backward!(grow, [4.0, 1.0, 2.0], nothing) == [4.0, 1.0, 2.0]   # V untouched
    @test forward!(grow, Λ) ≈ 1.1 .* Λ
    @test sum(forward!(grow, Λ)) ≈ 1.1 * sum(Λ)              # mass grew

    attr = ReproductionStage(layout; s = 0.9)
    backward!(attr, zeros(3), nothing)
    @test forward!(attr, Λ) ≈ 0.9 .* Λ                       # s < 1 ⇒ attrition

    fe = ReproductionStage(layout; s = FromEnv(:s))
    @test effective_env_slice(fe) == (:s,)
    backward!(fe, zeros(3), (s = 1.2,))
    @test forward!(fe, Λ) ≈ 1.2 .* Λ

    # Detrending by a balanced-growth factor g is `ReproductionStage(s = 1/g)` — no separate stage —
    # so the reciprocal exactly undoes a reproduction by the same factor.
    chain = ReproductionStage(layout; s = 1.05) ∘ ReproductionStage(layout; s = 1 / 1.05)
    backward!(chain, zeros(3), nothing)
    @test forward!(chain, copy(Λ)) ≈ Λ                       # (1.05)·(1/1.05)·Λ = Λ
end
