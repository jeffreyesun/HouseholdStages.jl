using Test
using HouseholdStages

# MixingStage (chosen lottery over two kernels): a = K_A·W, b = K_B·W, y = a − b, and per cell the
# θ ∈ [0,1] maximising θ·y − cost(θ), seated as θ* with V = b + θ*·y − cost(θ*) — the conjugate
# value computed FROM the cost, so the identity holds by construction. Checked against the
# quadratic default's closed form θ*(y) = clamp(κy, 0, 1) with stated tolerances, at the two bounds
# where the solver must land exactly, on a cost whose argmax has no closed form (against a fine θ
# grid), and, independently, by a brute max over a fine θ grid.
# Wrapped in a module so its fixture globals don't leak.

module MixingTest
using Test, HouseholdStages
using HouseholdStages.ForwardDiff: Dual, value, partials, tagtype
include("envelope_oracle.jl")

const mx_n  = 3
const mx_xs = [1.0, 2.0, 3.0]
const mx_layout = GriddedLayout(:x => Discrete(mx_xs))
const mx_KA = [0.9 0.1 0.0; 0.1 0.8 0.1; 0.0 0.1 0.9]
const mx_KB = [0.4 0.3 0.2; 0.4 0.4 0.4; 0.2 0.3 0.4]
const mx_κ  = 2.0
const mx_W  = [4.0, 1.0, 2.0]

# Closed-form reference for the default quadratic cost c(θ) = θ²/(2κ): θ*(y) = clamp(κy, 0, 1).
# The solver reproduces it to `MX_ATOL` — the Newton step on a linear F = y − θ/κ lands on κy to
# rounding, two orders inside the solver's own 1e-12 stopping tolerance.
const MX_ATOL = 1e-12

ref_value(W) = begin
    a = mx_KA' * W; b = mx_KB' * W; y = a .- b
    θ = clamp.(mx_κ .* y, 0.0, 1.0)
    (b .+ (θ .* y .- θ .^ 2 ./ (2mx_κ)), θ)
end

@testset "mixing — V = b + θ*·y − θ*²/(2κ) with θ* = clamp(κy, 0, 1)" begin
    stage   = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB, cost_scale = inv(mx_κ))
    V_start = backward!(stage, mx_W, NamedTuple())
    Vref, θref = ref_value(mx_W)
    @test V_start ≈ Vref atol = MX_ATOL
    @test persisted(stage).θstar ≈ θref atol = MX_ATOL

    # Brute max over a fine θ grid agrees (the conjugate identity IS the max, by construction).
    θgrid = range(0, 1; length = 2001)
    brute = [maximum(θ * (mx_KA' * mx_W)[x] + (1 - θ) * (mx_KB' * mx_W)[x] - θ^2 / (2mx_κ)
                     for θ in θgrid) for x in 1:mx_n]
    @test V_start ≈ brute atol = 1e-3
end

@testset "retention — K_A = I, pay to stay; θ* > 0 ⟺ staying dominates" begin
    W      = [4.0, 1.0, 2.5]                       # y = W − K_B·W clear of 0 on every cell
    stage  = RetentionStage(mx_layout; axis = :x, exit_kernel = mx_KB, cost_scale = inv(mx_κ))
    V      = backward!(stage, W, NamedTuple())
    exitV  = mx_KB' * W
    y      = W .- exitV
    θ      = clamp.(mx_κ .* y, 0.0, 1.0)
    @test V ≈ exitV .+ (θ .* y .- θ .^ 2 ./ (2mx_κ)) atol = MX_ATOL
    @test persisted(stage).θstar ≈ θ atol = MX_ATOL
    @test all((persisted(stage).θstar .> 0) .== (y .> 0))   # pay to stay exactly where staying dominates
end

@testset "mixing — a binding bound is seated EXACTLY, and the interior cell to the closed form" begin
    # `W` puts one cell at each bound and one interior (θ* = [1, 0, 0.2]). A bound is decided by a
    # sign test on the gain against the cost's own slope, so the seated weight there is the bound
    # itself, bit-for-bit, not a value that rounds to it.
    W      = [3.0, 1.0, 2.0]
    stage  = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB, cost_scale = inv(mx_κ))
    backward!(stage, W, NamedTuple())
    θ      = persisted(stage).θstar
    _, θref = ref_value(W)
    @test θ[1] === 1.0                       # κy ≥ 1: still climbing at the upper bound
    @test θ[2] === 0.0                       # y < 0: not climbing at the lower bound
    @test 0 < θ[3] < 1
    @test θ ≈ θref atol = MX_ATOL
end

@testset "mixing — a cost whose argmax has no closed form, against a fine θ grid" begin
    # c(θ) = θ²/2 + λ(e^θ − 1 − θ): strictly convex with c′(0) = 0, and c′ inverts only through
    # Lambert W — the case the stage solves for rather than being handed.
    λ      = 0.2
    c(θ)   = θ^2 / 2 + λ * (exp(θ) - 1 - θ)
    W      = [3.0, 1.0, 2.0]
    stage  = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB, cost = (θ; env) -> c(θ))
    V      = backward!(stage, W, NamedTuple())
    θ      = persisted(stage).θstar

    y      = (mx_KA' * W) .- (mx_KB' * W)
    θgrid  = range(0, 1; length = 200_001)                 # step 5e-6 ⇒ the argmax is within half of it
    obj(i) = θgrid .* y[i] .- c.(θgrid)
    brute  = [θgrid[argmax(obj(i))] for i in 1:mx_n]
    @test θ ≈ brute atol = 1e-5
    @test count(0 .< θ .< 1) == 2 && θ[2] === 0.0          # two interior cells, one at the lower bound
    # The solved optimum is no worse than the grid's best, and the value is the envelope at it.
    @test all(θ[i] * y[i] - c(θ[i]) >= maximum(obj(i)) - 1e-12 for i in 1:mx_n)
    @test V ≈ (mx_KB' * W) .+ (θ .* y .- c.(θ)) atol = MX_ATOL
end

@testset "mixing — seated-policy duality ⟨V,Λ⟩ = ⟨−cost(θ*),Λ⟩ + ⟨W,Λ_end⟩" begin
    stage   = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB, cost_scale = inv(mx_κ))
    V_start = backward!(stage, mx_W, NamedTuple())
    Λ_start = [0.2, 0.5, 0.3]
    Λ_end   = forward!(stage, Λ_start)
    @test sum(Λ_end) ≈ sum(Λ_start)                # both corners column-stochastic ⇒ the mixture is
    # V = Kᵀ_{θ*}W − c(θ*) and forward is K_{θ*} — the effective cost is the seat's scale times
    # the shape, read off the scratch field the sweep filled.
    κ   = stage.scratch.cost_scale.data
    cst = [κ * stage.spec.cost(t; env = NamedTuple()) for t in persisted(stage).θstar]
    @test sum(V_start .* Λ_start) ≈ sum(-cst .* Λ_start) + sum(mx_W .* Λ_end)
end

@testset "mixing — forward-mode Dual pass-through; θ* rides the buffer eltype" begin
    stage  = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB, cost_scale = inv(mx_κ))
    dstage = lift_jacobian(stage)
    Dm     = Dual{tagtype(eltype(V_start_buffer(dstage)))}       # the lift owns the tag
    Vd = backward!(dstage, Dm.(mx_W, 1.0), NamedTuple())
    @test eltype(Vd) <: Dual
    @test eltype(persisted(dstage).θstar) == eltype(Vd)     # the eltype contract: θ* rides the buffer
    # A uniform V_end shift leaves y = a − b unchanged (row-stochastic corners) ⇒ dV = 1 exactly.
    @test all(partials.(Vd, 1) .≈ 1.0)
end

@testset "mixing — Dual value tangent in a NON-uniform direction matches FD" begin
    # The uniform-shift test above has ẏ ≡ 0; this direction moves y, so it kills a mutation that
    # freezes y in the value line (V's tangent must carry θ*·ẏ through the conjugate identity).
    dW = [1.0, -2.0, 0.5]
    mk() = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB, cost_scale = inv(mx_κ))
    dstage = lift_jacobian(mk())
    Dm = Dual{tagtype(eltype(V_start_buffer(dstage)))}
    Vd = backward!(dstage, Dm.(mx_W, dW), NamedTuple())
    h  = 1e-6
    fd = (backward!(mk(), mx_W .+ h .* dW, NamedTuple()) .-
          backward!(mk(), mx_W .- h .* dW, NamedTuple())) ./ (2h)
    @test maximum(abs, partials.(Vd, 1) .- fd) < 1e-6
end

@testset "mixing — the seated θ* carries the Fenchel tangent: κ·ẏ interior, EXACT 0 at either clamp" begin
    # This `W` puts one cell at each clamp and one interior (θ* = [1, 0, 0.2]), so a single fixture
    # exercises all three branches of the quadratic default's `θ*(y) = clamp(κy, 0, 1)`, whose
    # tangent is analytic: `κ·ẏ` where the clamp is slack and exactly zero where it binds.
    W, dW  = [3.0, 1.0, 2.0], [1.0, -2.0, 0.5]
    mk()   = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB, cost_scale = inv(mx_κ))
    dstage = lift_jacobian(mk())
    Dm     = Dual{tagtype(eltype(V_start_buffer(dstage)))}
    backward!(dstage, Dm.(W, dW), NamedTuple())
    θd     = persisted(dstage).θstar
    slack  = 0.0 .< value.(θd) .< 1.0
    @test count(slack) == 1 && count(value.(θd) .== 0.0) == 1 && count(value.(θd) .== 1.0) == 1
    @test partials.(θd, 1)[slack] ≈ (mx_κ .* ((mx_KA' - mx_KB') * dW))[slack]
    @test all(iszero, partials.(θd, 1)[.!slack])   # a binding bound's tangent is EXACTLY zero

    envelope_vs_reoptimize(() -> (; stage = mk(), V_end = W, env = NamedTuple());
                           mode = :V_end, direction = dW, h = 1e-6, label = "Mixing",
                           policy_of = st -> persisted(st).θstar)
end

@testset "mixing — an env-carried κ reaches the solve through the scale, with its Dual tangent" begin
    # κ rides the cost scale: the cost is κ·θ²/2, so the default's weight is clamp(y/κ, 0, 1) at the
    # env value, and the policy and value tangents in κ come back through the solver's IFT seat.
    W     = [3.0, 1.0, 2.0]              # one cell at each clamp and one interior at the new scale
    κ0    = inv(mx_κ)
    mk()  = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB, cost_scale = FromEnv(:κ))
    stage = mk()
    V     = backward!(stage, W, (; κ = κ0))
    Vref, θref = ref_value(W)
    @test V ≈ Vref atol = MX_ATOL
    @test persisted(stage).θstar ≈ θref atol = MX_ATOL

    # The tangent in κ through the shared envelope oracle; the two absolute bars the oracle does not
    # impose stay: the FD value gap, and the live channel against a primal-seated zero.
    build() = (; stage = mk(), V_end = W, env = (; κ = κ0))
    p = envelope_vs_reoptimize(build; mode = :env, direction = (; κ = 1.0), h = 1e-6, rtol = 1e-5,
                               policy_of = st -> persisted(st).θstar, label = "Mixing κ scale")
    @test maximum(abs, p.policy_ad .- p.policy_fd) ≤ 1e-5
    @test maximum(abs, p.value_ad .- p.value_fd) ≤ 1e-6
    @test maximum(abs, p.value_ad) > 1e-3           # the channel is live, not a zero seat

    # The shape may still read `env` itself: the scale is one factor, the shape another.
    shadow = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB,
                         cost = (θ; env) -> θ^2 / (2 * env.κ))
    @test backward!(shadow, W, (; κ = mx_κ)) ≈ Vref atol = MX_ATOL
    @test persisted(shadow).θstar ≈ θref atol = MX_ATOL
end

@testset "mixing — a per-cell cost_scale equals the constant builds cell by cell" begin
    cell = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB,
                       cost_scale = (; x) -> 0.4 + 0.1x)
    Vc   = copy(backward!(cell, mx_W, NamedTuple()))
    θc   = copy(persisted(cell).θstar)
    Vone = similar(Vc); θone = similar(θc)
    for i in eachindex(mx_xs)
        κi  = 0.4 + 0.1 * mx_xs[i]
        one = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB, cost_scale = κi)
        Vone[i] = backward!(one, mx_W, NamedTuple())[i]
        θone[i] = persisted(one).θstar[i]
    end
    @test maximum(abs, θc .- θone) < 1e-12
    @test maximum(abs, Vc .- Vone) < 1e-12
end

@testset "mixing — a K_A closure reading env refills and moves θ*" begin
    # A fresh column-stochastic matrix per env value; the first sweep fills the NaN-seated field and
    # a later env change must refill it through the kernel's field pair and move the solved weight.
    rot(p) = [1 - p p 0.0; 0.0 1 - p p; p 0.0 1 - p]
    mkclose() = MixingStage(mx_layout; axis = :x, K_A = (; env) -> rot(env.p), K_B = mx_KB)
    stage = mkclose()
    backward!(stage, mx_W, (; p = 0.0))
    θloose = copy(persisted(stage).θstar)
    backward!(stage, mx_W, (; p = 0.9))
    @test persisted(stage).θstar != θloose
end

@testset "mixing — the stochastic guard refuses a bad matrix at construction and at a refill" begin
    bad = copy(mx_KA); bad[1, 1] = 2.0
    @test_throws "K_A" MixingStage(mx_layout; axis = :x, K_A = bad, K_B = mx_KB)
    @test_throws "K_B" MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = bad)
    # A NaN inside a filled matrix falls through to the refusal, same as any other bad entry.
    naned = copy(mx_KA); naned[2, 2] = NaN
    @test_throws "K_A" MixingStage(mx_layout; axis = :x, K_A = naned, K_B = mx_KB)
    # An all-NaN constant is a constant, not an unfilled field: it is refused by name.
    @test_throws "K_A" MixingStage(mx_layout; axis = :x, K_A = fill(NaN, mx_n, mx_n), K_B = mx_KB)
    @test_throws "K_B" MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = fill(NaN, mx_n, mx_n))
    # An env-reading matrix is checked on the sweep that first fills it.
    sbad = MixingStage(mx_layout; axis = :x,
                       K_A = (; env) -> env.p * bad + (1 - env.p) * mx_KA, K_B = mx_KB)
    @test all(isfinite, backward!(sbad, mx_W, (; p = 0.0)))
    @test_throws "K_A" backward!(sbad, mx_W, (; p = 1.0))
end

@testset "mixing — the three θ-stages run with env = nothing" begin
    mix = MixingStage(mx_layout; axis = :x, K_A = mx_KA, K_B = mx_KB)
    @test all(isfinite, backward!(mix, mx_W, nothing))
    @test all(isfinite, persisted(mix).θstar)
    xs     = collect(0.0:0.5:10.0)
    layout = GriddedLayout(:x => GriddedContinuous(xs))
    V_end  = @. 2.0 * exp(-(xs - 5.0)^2 / 4.0)
    spread = MeanPreservingSpreadStage(layout; axis = :x, θ_max = 2.0)
    load   = GaussianLoadingStage(layout; axis = :x, anchor = 1.02,
                                  increment_mean = 0.03, increment_sd = 0.2)
    @test all(isfinite, backward!(spread, V_end, nothing))
    @test all(isfinite, backward!(load, V_end, nothing))
end

end # module
