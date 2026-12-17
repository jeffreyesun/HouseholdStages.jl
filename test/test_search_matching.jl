using Test
using HouseholdStages

# SearchMatchingStage (derived sugar): one call returning the
# separation `MarkovStage ∘` job-search `MixingStage` pair on a 2-level `:emp` axis, with the
# entropy-family probability cost c(p) = κ·((1−p)log(1−p) + p), κ = χ/(A·θ), single-homed in the
# sugar, whose Fenchel argmax is p*(y) = clamp(1 − exp(−y·Aθ/χ), 0, 1). Checked: leaf-level
# equivalence with the hand-written pair to 1e-14, policy readback through the chain (interior
# on unemployed cells, exactly 0.0 on employed), the tightness comparative static via env and
# via a scalar `tightness`, the closed-form p* against a hand-computed gap y = a − b, and the
# 2-level-axis assert. Wrapped in a module so fixture globals don't leak.

module SearchMatchingSugarTest
using Test, HouseholdStages
using HouseholdStages.ForwardDiff: Dual, partials, tagtype

const sm_χ   = 0.5
const sm_A   = 0.5
const sm_δ   = 0.1
const sm_env = (; θ = 1.5)
const sm_xs  = [0.5, 1.0, 2.0]                        # the spectator axis grid
const sm_lay = GriddedLayout(:x   => Discrete(sm_xs),                    # spectator axis
                             :emp => Discrete([:unemp, :emp]))           # 1 = unemployed, 2 = employed
const sm_W   = [1.0 4.0; 0.5 3.0; 2.0 6.0]     # V_end (x, emp): employment worth more everywhere
const sm_Λ   = [0.10 0.20; 0.15 0.25; 0.05 0.25]

sugar(; kw...) = SearchMatchingStage(sm_lay; separation = sm_δ, effort_cost_scale = sm_χ,
                                     matching_efficiency = sm_A, kw...)

"The hand-written pair the sugar replaces, at a fixed tightness θ (constant κ_s)."
function manual_chain(θ)
    κ_s = sm_χ / (sm_A * θ)
    matching = MixingStage(sm_lay; axis = :emp,
        K_A    = [0.0 0.0; 1.0 1.0],                              # search succeeds → employed
        K_B    = [1.0 0.0; 0.0 1.0],                              # search fails → stay
        cost   = (p; env) -> κ_s * ((1 - p) * log1p(-min(p, one(p) - eps(one(p)))) + p))
    sep = MarkovStage(sm_lay; axis = :emp, transition_matrix = [1.0 sm_δ; 0.0 1.0 - sm_δ])
    return sep ∘ matching
end

@testset "search-matching sugar ≡ manual MarkovStage ∘ MixingStage (1e-14)" begin
    chain = sugar()                                # default tightness reads env.θ
    ref   = manual_chain(sm_env.θ)
    @test length(chain.buffer.stages) == 2         # flat: the same two leaves as the hand-written pair
    V, Vr = backward!(chain, sm_W, sm_env), backward!(ref, sm_W, sm_env)
    @test maximum(abs, V .- Vr) < 1e-14
    Λ, Λr = forward!(chain, sm_Λ), forward!(ref, sm_Λ)
    @test maximum(abs, Λ .- Λr) < 1e-14
end

@testset "policy readback through the chain — interior p* unemployed, exactly 0.0 employed" begin
    chain = sugar()
    backward!(chain, sm_W, sm_env)
    p = persisted(components(chain)[2]).θstar               # the job-search MixingStage leaf
    @test size(p) == (3, 2)
    @test all(0 .< p[:, 1] .< 1)                   # unemployed: interior search
    @test all(p[:, 2] .== 0.0)                     # employed columns coincide ⇒ degenerate, exactly 0
end

@testset "closed form p* = clamp(1 − exp(−y·Aθ/χ), 0, 1) at hand-computed y = a − b" begin
    chain = sugar()
    backward!(chain, sm_W, sm_env)
    # On the unemployed cells: a = (K_A·W)ᵤ = W[:, emp], b = (K_B·W)ᵤ = W[:, unemp].
    y = sm_W[:, 2] .- sm_W[:, 1]
    @test persisted(components(chain)[2]).θstar[:, 1] ≈ clamp.(1 .- exp.(-y .* sm_A .* sm_env.θ ./ sm_χ), 0.0, 1.0)
end

@testset "tightness comparative static — p* rises with env.θ; scalar tightness matches" begin
    p_loose = (c = sugar(); backward!(c, sm_W, (; θ = 0.5)); copy(persisted(components(c)[2]).θstar[:, 1]))
    p_tight = (c = sugar(); backward!(c, sm_W, (; θ = 2.0)); copy(persisted(components(c)[2]).θstar[:, 1]))
    @test all(p_tight .> p_loose)                  # tighter market ⇒ cheaper search ⇒ more of it
    scalar = sugar(tightness = 2.0)                # Real tightness: no env read at all
    backward!(scalar, sm_W, NamedTuple())
    @test persisted(components(scalar)[2]).θstar[:, 1] ≈ p_tight
end

@testset "2-level axis assert — a 3-level axis throws at construction" begin
    lay3 = GriddedLayout(:emp => Discrete([:u, :e, :retired]))
    @test_throws ArgumentError SearchMatchingStage(lay3; separation = sm_δ,
        effort_cost_scale = sm_χ, matching_efficiency = sm_A, tightness = 1.0)
end

@testset "a separation closure over the stage's own axis is refused by name" begin
    @test_throws "`separation` reads (:emp,)" sugar(separation = (; emp) -> emp === :emp ? 0.0 : 0.3, tightness = 1.0)
    @test_throws "itself the transition along `emp`" sugar(separation = (; before) -> 0.1, tightness = 1.0)
end

@testset "the four parameters as FromEnv sources ≡ the constant build" begin
    src = SearchMatchingStage(sm_lay; separation = FromEnv(:δ), effort_cost_scale = FromEnv(:χ),
                              matching_efficiency = FromEnv(:A), tightness = FromEnv(:θ))
    envsrc = (; δ = sm_δ, χ = sm_χ, A = sm_A, θ = sm_env.θ)
    cref   = sugar()
    Vs, Vc = copy(backward!(src, sm_W, envsrc)), copy(backward!(cref, sm_W, sm_env))
    @test maximum(abs, Vs .- Vc) < 1e-14
    Λs = copy(forward!(src, sm_Λ)); Λc = copy(forward!(cref, sm_Λ))
    @test maximum(abs, Λs .- Λc) < 1e-14
end

@testset "a dep-closure effort_cost_scale varies along the spectator axis" begin
    stage = SearchMatchingStage(sm_lay; separation = sm_δ,
                                effort_cost_scale = (; x, env) -> env.χ * (1 + 0.1x),
                                matching_efficiency = sm_A)
    @test all(isfinite, backward!(stage, sm_W, (; χ = sm_χ, θ = sm_env.θ)))
    p = persisted(components(stage)[2]).θstar
    y = sm_W[:, 2] .- sm_W[:, 1]
    for i in 1:3
        χi = sm_χ * (1 + 0.1 * sm_xs[i])
        @test p[i, 1] ≈ clamp(1 - exp(-y[i] * sm_A * sm_env.θ / χi), 0.0, 1.0) atol = 1e-6
    end
end

@testset "the p* tangents in χ and in env θ match the closed form" begin
    mk() = SearchMatchingStage(sm_lay; separation = sm_δ, effort_cost_scale = FromEnv(:χ),
                               matching_efficiency = sm_A)
    d  = lift_jacobian(mk())
    D  = Dual{tagtype(eltype(V_start_buffer(d)))}
    y  = sm_W[:, 2] .- sm_W[:, 1]
    g  = @. exp(-y * sm_A * sm_env.θ / sm_χ)
    dχ = @. -g * y * sm_A * sm_env.θ / sm_χ^2
    dθ = @.  g * y * sm_A / sm_χ
    backward!(d, sm_W, (; χ = D(sm_χ, 1.0), θ = D(sm_env.θ, 0.0)))
    pχ = partials.(copy(persisted(components(d)[2]).θstar)[:, 1], 1)
    backward!(d, sm_W, (; χ = D(sm_χ, 0.0), θ = D(sm_env.θ, 1.0)))
    pθ = partials.(copy(persisted(components(d)[2]).θstar)[:, 1], 1)
    @test maximum(abs, pχ .- dχ) < 1e-6
    @test maximum(abs, pθ .- dθ) < 1e-6
end

@testset "a layout-shaped array parameter is refused by name" begin
    arr = ones(length(sm_xs), 2)                   # a whole layout-shaped array, not a scalar per cell
    @test_throws "matching_efficiency" backward!(sugar(matching_efficiency = arr), sm_W, sm_env)
    @test_throws "separation" sugar(separation = arr)
end

end # module
