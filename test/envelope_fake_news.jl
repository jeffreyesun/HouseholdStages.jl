using Test
using HouseholdStages

# Test models T1 and T2 of `stages_paper/paper/theory/envelope_driver_spec.md` §9, §8(d)'s first
# bound — the envelope driver's `J` against `compute_fake_news_ssj` at `mode = :dual`, `1e-10`
# relative, with the sequences whole — §8(d)'s second bound on the compressed driver at the full
# tier, §5's flags and §1's refusals, and §4's `demeaned = false` path on T1 with survival and an
# inflow. The envelope call solves the steady state first and the `:dual` lane's setup reuses it
# from the buffers, so both drivers differentiate one and the same base point. Beside these, the
# two generators of §5's sequence: `:tangent` against `:envelope` on T1 and against the `:dual`
# lane on T3, its counters, its reported envelope residual, and the refusal of any other choice.

# T1 — the logit-savings Aiyagari #
#---------------------------------#

"Rouwenhorst's discretization of a log-AR(1) into an `N`-state chain: levels `y_grid` mean-normalized to 1 and the row-stochastic `T`; the offline routine of `examples/income_ar1/model.jl`, kept here so the test file builds its own model."
function _efn_rouwenhorst(ρ::Real, σ_ε::Real, N::Int)
    p = (1 + ρ) / 2
    Θ = [p (1 - p); (1 - p) p]
    for n in 3:N
        z = zeros(n, n)
        z[1:n-1, 1:n-1] .+= p    .* Θ
        z[1:n-1, 2:n]   .+= (1 - p) .* Θ
        z[2:n, 1:n-1]   .+= (1 - p) .* Θ
        z[2:n, 2:n]     .+= p    .* Θ
        z[2:n-1, :]    ./= 2
        Θ = z
    end
    ψ      = σ_ε * sqrt((N - 1) / (1 - ρ^2))
    y_grid = exp.(collect(range(-ψ, ψ; length = N)))
    π      = fill(1 / N, N)
    for _ in 1:10_000
        π_next = vec(π' * Θ)
        maximum(abs, π_next - π) < 1e-14 && (π = π_next; break)
        π = π_next
    end
    y_grid ./= only(π' * y_grid)
    return y_grid, Θ
end

"""
T1's moment-free chain: `MarkovStage` on a 7-state Rouwenhorst income axis (ρ = 0.90, σ_ε = 0.20,
mean 1) ∘ `LogitChoiceStage` over an `nwealth`-node asset grid on `[0, 1]` at temperature 0.05 with
payoff `u(c) = log c` on `c = (1+r)a + w z − a'` ∘ `TimeDiscountingStage(β = 0.96)`, reading `r` and
`w` from `env`; the layout comes back beside it because the survival extension mounts leaves on it.
Each call builds fresh leaves — a stage is owned by one chain.
"""
function _efn_savings_chain(nwealth::Int)
    y_grid, Θ = _efn_rouwenhorst(0.90, 0.20, 7)
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, 1.0, nwealth),
                           :income => Discrete(y_grid))
    A      = axis_grid(layout, :wealth)
    cost   = (; income, env) -> begin
        cash = (1 + env.r) .* A .+ env.w .* income
        -log.(max.(cash' .- A, 1e-12))                       # −u(c): row destination, column origin
    end
    return layout, (MarkovStage(layout; axis = :income, transition_matrix = Θ') ∘
                    LogitChoiceStage(layout; axis = :wealth, cost_matrix = cost, ε = 0.05) ∘
                    TimeDiscountingStage(layout; β = 0.96))
end

"T1 — §9's logit-savings Aiyagari — the savings chain emitting `assets` (end-side, the wealth level) and `income_mean` (start-side, the income level)."
function _efn_t1(nwealth::Int)
    _, chain = _efn_savings_chain(nwealth)
    return with_moments(chain; assets = at_end(:wealth), income_mean = at_start(:income))
end

"""
T1 with survival and an inflow (§4's `demeaned = false` block): a `PointwiseScaleStage(0.98|0.98)`
between the discount and an `EntryStage` whose constant inflow `(1 − s)/(nwealth·7)` replaces the
mass the scale removes. Both scale sides are equal, so the period kernel keeps the envelope class
and the `:dual` lane stays exact, but it maps `𝟙` to `0.98·𝟙` and §4 reports `demeaned = false`.
"""
function _efn_t1_survival(nwealth::Int)
    layout, chain = _efn_savings_chain(nwealth)
    s = 0.98
    return with_moments(chain ∘ PointwiseScaleStage(layout; backward = s, forward = s) ∘
                        EntryStage(layout; entry = (1 - s) / (nwealth * 7));
                        assets = at_end(:wealth), income_mean = at_start(:income))
end

"""
T2: T1 with an attention leaf in the shape of `examples/rational_inattention/model.jl`'s — a
`MeanPreservingSpreadStage` on the wealth axis, with its own quadratic cost in place of the
example's mutual information, on T1's layout (`θ_max = 1.0`, cost `λ·θ²` at `λ = 0.01`, which
`env` supplies beside) — appended after the discount.
"""
function _efn_t2(nwealth::Int)
    y_grid, Θ = _efn_rouwenhorst(0.90, 0.20, 7)
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, 1.0, nwealth),
                           :income => Discrete(y_grid))
    A      = axis_grid(layout, :wealth)
    cost   = (; income, env) -> begin
        cash = (1 + env.r) .* A .+ env.w .* income
        -log.(max.(cash' .- A, 1e-12))
    end
    attention = MeanPreservingSpreadStage(layout; axis = :wealth, θ_max = 1.0,
                                          cost = (θ; env) -> env.λ * θ^2)
    return with_moments(MarkovStage(layout; axis = :income, transition_matrix = Θ') ∘
                        LogitChoiceStage(layout; axis = :wealth, cost_matrix = cost, ε = 0.05) ∘
                        TimeDiscountingStage(layout; β = 0.96) ∘ attention;
                        assets = at_end(:wealth), income_mean = at_start(:income))
end

# §8(d)'s first bound, and §6's counters, for one model at one tier #
#-------------------------------------------------------------------#

"""
One tier of the agreement acceptance (§8(d)'s first bound): the envelope driver on the sequences
whole — `compress = false, truncate = false`, the configuration the core card pinned — against the
`:dual` lane on the same block, `1e-10` relative on every `(input, output)` pair, with the report's
counters matching the sweep arithmetic of §6: one V-seeded sweep per `n_dual` columns of each
input's sequence (the `𝟙` direction joining the first batch fits under the same ceiling), one
X-seeded sweep per input batch, the identity check, and one `forward_adjoint!` per sequence step.
"""
function _efn_agree(hh, env, T::Int; demeaned::Bool = true)
    J_env, report = envelope_fake_news(hh, env, T; inputs = (:r, :w), outputs = (:assets, :income_mean),
                                       compress = false, truncate = false)
    J_ssj         = compute_fake_news_ssj(hh, env, T; mode = :dual, inputs = (:r, :w), outputs = (:assets, :income_mean))
    pairs         = [(i, o) for i in (:r, :w), o in (:assets, :income_mean)]
    @test Set(keys(J_env)) == Set(pairs)
    @test all(p -> J_env[p] isa Matrix{Float64} && size(J_env[p]) == (T, T), pairs)
    for p in pairs
        @test maximum(abs, J_env[p] - J_ssj[p]) ≤ 1e-10 * max(1, maximum(abs, J_ssj[p]))
    end
    @test report.sweeps == 2 * ceil(Int, (T - 1) / 8) + 1 + 1
    @test report.kernel_applies == 2 * (T - 2) + 2 * (T - 2) + 1
    @test report.demeaned === demeaned
    @test report.s_gen == T - 1 && report.t_star == T - 1
    @test all(m -> m == T - 1, values(report.m))
    @test report.envelope_residual ≤ 1e-6
    return nothing
end

# The two tiers of §10: smoke at T = 20 and 30 asset nodes, full at T = 300 and 200. #
#------------------------------------------------------------------------------------#

@testset "envelope_fake_news — T1, smoke tier (T = 20, 30 asset nodes)" begin
    _efn_agree(_efn_t1(30), (; r = 0.03, w = 1.0), 20)
end

@testset "envelope_fake_news — T2, smoke tier (T = 20, 30 asset nodes)" begin
    _efn_agree(_efn_t2(30), (; r = 0.03, w = 1.0, λ = 0.01), 20)
end

@testset "envelope_fake_news — T1, full tier (T = 300, 200 asset nodes)" begin
    _efn_agree(_efn_t1(200), (; r = 0.03, w = 1.0), 300)
end

@testset "envelope_fake_news — T2, full tier (T = 300, 200 asset nodes)" begin
    _efn_agree(_efn_t2(200), (; r = 0.03, w = 1.0, λ = 0.01), 300)
end

@testset "envelope_fake_news — demeaned = false: T1 with survival and inflow, smoke tier (T = 20)" begin
    _efn_agree(_efn_t1_survival(30), (; r = 0.03, w = 1.0), 20; demeaned = false)
end

# §8(d)'s second bound and §5's flags, on the driver at its defaults #
#--------------------------------------------------------------------#

"""
One tier of the compression acceptance (§8(d)'s second bound): the driver at its defaults against
the uncompressed, untruncated run of the same block — `‖J − J_uncompressed‖ ≤ tol·max(1, max|J|)` on
every pair at the `1e-8` `Float64` default, with `m < s_gen` so the bound is read where the basis
actually dropped columns, an error estimate finite and no looser than the observed difference
divided by ten, and the report's counters again matching §6: the `𝟙` direction rides the first
batch of each input's basis sweeps, and the sequence recursions cost `s_gen − 1`
`forward_adjoint!` per input.
"""
function _efn_compressed(hh, env, T::Int)
    kwargs = (inputs = (:r, :w), outputs = (:assets, :income_mean))
    cmp, unc = envelope_fake_news(hh, env, T; kwargs...),
               envelope_fake_news(hh, env, T; kwargs..., compress = false, truncate = false)
    pairs = [(i, o) for i in (:r, :w), o in (:assets, :income_mean)]
    @test cmp.report.demeaned === true
    @test cmp.report.s_gen < T - 1 && cmp.report.t_star < T - 1
    @test all(4 ≤ cmp.report.m[i] < cmp.report.s_gen for i in (:r, :w))
    for p in pairs
        @test maximum(abs, cmp.J[p] - unc.J[p]) ≤ 1e-8 * max(1, maximum(abs, unc.J[p]))
    end
    diff = maximum(maximum(abs, cmp.J[p] - unc.J[p]) for p in pairs)
    @test isfinite(cmp.report.error_estimate) && 10 * cmp.report.error_estimate ≥ diff
    @test cmp.report.sweeps == 1 + sum(ceil(Int, (cmp.report.m[i] + 1) / 8) for i in (:r, :w)) + 1
    @test cmp.report.kernel_applies == 2 * (T - 2) + 2 * (cmp.report.s_gen - 1) + 1
    @test Set(keys(cmp.report.lambda2)) == Set((:assets, :income_mean))
    @test cmp.report.envelope_residual ≤ 1e-6
    return nothing
end

@testset "envelope_fake_news — T1 compressed, full tier (T = 300, 200 asset nodes)" begin
    _efn_compressed(_efn_t1(200), (; r = 0.03, w = 1.0), 300)
end

@testset "envelope_fake_news — T2 compressed, full tier (T = 300, 200 asset nodes)" begin
    _efn_compressed(_efn_t2(200), (; r = 0.03, w = 1.0, λ = 0.01), 300)
end

# The two generators of §5's sequence: §3's value tangent against §2's closed form #
#---------------------------------------------------------------------------------#

@testset "envelope_fake_news — the :tangent generator on T1, smoke tier (T = 20, 30 asset nodes)" begin
    hh, env, T = _efn_t1(30), (; r = 0.03, w = 1.0), 20
    kwargs = (inputs = (:r, :w), outputs = (:assets, :income_mean))
    for flags in (NamedTuple(), (compress = false, truncate = false))   # compressed, and whole
        tan = envelope_fake_news(hh, env, T; kwargs..., flags..., generator = :tangent)
        enc = envelope_fake_news(hh, env, T; kwargs..., flags...)
        @test tan.report.generator === :tangent && enc.report.generator === :envelope
        @test tan.report.s_gen == enc.report.s_gen && tan.report.demeaned === enc.report.demeaned
        for p in keys(enc.J)
            @test maximum(abs, tan.J[p] - enc.J[p]) ≤ 1e-10 * max(1, maximum(abs, enc.J[p]))
        end
    end
    raw = envelope_fake_news(hh, env, T; kwargs..., compress = false, truncate = false, generator = :tangent)
    @test raw.report.tangent_sweeps == 2 * (T - 2)
    @test raw.report.sweeps == 2 * ceil(Int, (T - 1) / 8) + 2 + 2 * (T - 2)  # §6's counts, plus the sequence's own
    @test raw.report.kernel_applies == 2 * (T - 2) + 1   # the sequence recursions cost sweeps, not kernel products
end

@testset "envelope_fake_news — the :tangent generator compressed, full tier (T = 300, 200 asset nodes)" begin
    hh, env, T = _efn_t1(200), (; r = 0.03, w = 1.0), 300
    kwargs = (inputs = (:r, :w), outputs = (:assets, :income_mean))
    cmp = envelope_fake_news(hh, env, T; kwargs..., generator = :tangent)
    raw = envelope_fake_news(hh, env, T; kwargs..., compress = false, truncate = false, generator = :tangent)
    for p in keys(cmp.J)
        @test maximum(abs, cmp.J[p] - raw.J[p]) ≤ 1e-8 * max(1, maximum(abs, raw.J[p]))
    end
    @test cmp.report.s_gen < T - 1 && cmp.report.t_star < T - 1
    @test all(4 ≤ cmp.report.m[i] < cmp.report.s_gen for i in (:r, :w))
    @test cmp.report.tangent_sweeps == 2 * (cmp.report.s_gen - 1)
end

@testset "envelope_fake_news — §5's flags honoured and §1's refusals, smoke tier (T = 20, 30 nodes)" begin
    hh, env, T = _efn_t1(30), (; r = 0.03, w = 1.0), 20
    kwargs = (inputs = (:r, :w), outputs = (:assets, :income_mean))
    full  = envelope_fake_news(hh, env, T; kwargs..., compress = false, truncate = false)
    @test full.report.s_gen == full.report.t_star == T - 1
    loose = envelope_fake_news(hh, env, T; kwargs..., tol = 0.05)
    @test loose.report.s_gen < T - 1 == loose.report.t_star     # tol stops the s-side; at T = 20 the norms of the E-side never reach it
    @test loose.report.sweeps == 1 + sum(ceil(Int, (loose.report.m[i] + 1) / 8) for i in (:r, :w)) + 1
    @test loose.report.kernel_applies == 2 * (T - 2) + 2 * (loose.report.s_gen - 1) + 1
    for p in keys(full.J)
        @test maximum(abs, loose.J[p] - full.J[p]) ≤ 0.05 * max(1, maximum(abs, full.J[p]))
    end
    wide = envelope_fake_news(hh, env, T; kwargs..., drop_tol = 0.2)
    @test wide.report.s_gen == T - 1                             # drop_tol never decides generation
    @test all(wide.report.m[i] < full.report.m[i] for i in (:r, :w))
    nocomp = envelope_fake_news(hh, env, T; kwargs..., compress = false)
    @test all(nocomp.report.m[i] == nocomp.report.s_gen for i in (:r, :w))
    none = envelope_fake_news(hh, env, T; kwargs..., verify = :none)
    @test none.report.envelope_residual === nothing
    @test none.report.sweeps == sum(ceil(Int, (none.report.m[i] + 1) / 8) for i in (:r, :w)) + 1
    @test_throws "eps" envelope_fake_news(hh, env, T; kwargs..., tol = eps(Float64) / 2)
    @test_throws "eps" envelope_fake_news(hh, env, T; kwargs..., envelope_tol = eps(Float64) / 2)
end

@testset "envelope_fake_news — §2's refusals come before the base point is seated" begin
    env = (; r = 0.03, w = 1.0)
    y_grid, Θ = _efn_rouwenhorst(0.90, 0.20, 7)
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, 1.0, 30), :income => Discrete(y_grid))
    A      = axis_grid(layout, :wealth)
    cost   = (; income, env) -> -log.(max.(((1 + env.r) .* A .+ env.w .* income)' .- A, 1e-12))
    fresh_shock_and_choice() = MarkovStage(layout; axis = :income, transition_matrix = Θ') ∘
                               LogitChoiceStage(layout; axis = :wealth, cost_matrix = cost, ε = 0.05)
    nodisc = with_moments(fresh_shock_and_choice(); assets = at_end(:wealth))
    @test_throws "has no discount leaf" envelope_fake_news(nodisc, env, 20; inputs = (:r,), outputs = (:assets,))
    lopsided = with_moments(fresh_shock_and_choice() ∘ TimeDiscountingStage(layout; β = 0.96) ∘
                            PointwiseScaleStage(layout; backward = 0.9, forward = 0.95); assets = at_end(:wealth))
    @test_throws "needs scalar discounts and envelope-adjoint scales" envelope_fake_news(lopsided, env, 20; inputs = (:r,), outputs = (:assets,))
end

@testset "envelope_fake_news — an unlisted generator is refused, before the base point is seated" begin
    hh, env = _efn_t1(30), (; r = 0.03, w = 1.0)
    kwargs = (inputs = (:r, :w), outputs = (:assets, :income_mean))
    @test_throws "generator = :spectral" envelope_fake_news(hh, env, 20; kwargs..., generator = :spectral)
    # An `env` with no inputs seats nothing to refuse against: naming `:spectral` here is what shows
    # the refusal precedes the setup's seating rather than racing it.
    @test_throws "generator = :spectral" envelope_fake_news(_efn_t1(30), NamedTuple(), 20; generator = :spectral)
end

# The §8(a)–(c) battery, §8(a)'s convergence on T3, the `Float32` case, and §2's remaining refusals #
#---------------------------------------------------------------------------------------------------#

module EFNLottery
    include(joinpath(@__DIR__, "..", "examples", "aiyagari", "model.jl"))
end

"""
T3 — §9's lottery block, `examples/aiyagari` at `N_w` log-spaced asset nodes: the
`ContinuousArgmaxStage` household, envelope-adjoint only to its grid spacing (Theorem 2(i)). Its `r`
and `w` arrive through closures over `env`, so the services must be told `inputs = (:r, :w)`.
Each call builds a fresh household.
"""
_efn_t3(nwealth::Int) = EFNLottery.aiyagari_household(EFNLottery.AiyagariParams(N_w = nwealth))

"""
T1 at `Float32`: the savings chain on a retyped layout — the leaf allocators convert the closure's
`Float64` literals and the Float64 transition at fill time, which is §6.3's contract.
"""
function _efn_t1_f32(nwealth::Int)
    y_grid, Θ = _efn_rouwenhorst(0.90, 0.20, 7)
    layout = GriddedLayout(Float32, :wealth => GriddedContinuous(0.0, 1.0, nwealth),
                           :income => Discrete(y_grid))
    A      = axis_grid(layout, :wealth)
    cost   = (; income, env) -> begin
        cash = (1 + env.r) .* A .+ env.w .* income
        -log.(max.(cash' .- A, 1e-12))
    end
    return with_moments(MarkovStage(layout; axis = :income, transition_matrix = Θ') ∘
                        LogitChoiceStage(layout; axis = :wealth, cost_matrix = cost, ε = 0.05) ∘
                        TimeDiscountingStage(layout; β = 0.96);
                        assets = at_end(:wealth), income_mean = at_start(:income))
end

"""
The exact-grade §8(a)–(b) bars read off one battery run: the envelope identity at `1e-10` on the two
seeded directions and the smooth one, and §8(b)'s Φ𝟙, symmetry and quadratic form at their bars.
Returns the residuals for the caller's §8(c) line, which differs between T1 (asserted) and T2 (reported).
"""
function _efn_battery_read(hh, env, T::Int; kwargs...)
    res = envelope_battery(hh, env, T; kwargs...)
    @test maximum(res.envelope) ≤ 1e-10 && res.envelope_smooth ≤ 1e-10
    @test res.phi_ones ≤ 1e-10 && res.phi_symmetry ≤ 1e-10 && res.phi_quadratic ≤ 1e-12
    @test all(isfinite(r) for v in values(res.reciprocity) for r in v)
    return res
end

@testset "envelope_battery — §8(a)–(c) on T1, smoke tier (T = 20, 30 asset nodes)" begin
    res = _efn_battery_read(_efn_t1(30), (; r = 0.03, w = 1.0), 20;
                            inputs = (:r, :w), outputs = (:assets, :income_mean))
    @test all(maximum(res.reciprocity[i]) ≤ 1e-6 for i in (:r, :w))   # §8(c)'s mixed-partial identity, per input
end

@testset "envelope_battery — §8(a)–(b) on T2, smoke tier (T = 20, 30 asset nodes)" begin
    res = _efn_battery_read(_efn_t2(30), (; r = 0.03, w = 1.0, λ = 0.01), 20;
                            inputs = (:r, :w), outputs = (:assets, :income_mean))
    @info "envelope_battery on T2: §8(c)'s boundary residual, reported and not asserted" res.reciprocity
    # §8(c) on T2: the spread's maximizer sits at its bound over part of the grid, where the mixed
    # partial does not exist — the boundary residual (measured 2.4e-3 to 4.7e-3) is reported and the
    # interior, the Φ symmetry asserted above, is what stands.
end

@testset "envelope_battery — §8(a)'s convergence on T3, in the asymptotic range (200 and 400 asset nodes)" begin
    res200 = envelope_battery(_efn_t3(200), (; r = 0.03, w = 1.0), 2; inputs = (:r, :w))
    res400 = envelope_battery(_efn_t3(400), (; r = 0.03, w = 1.0), 2; inputs = (:r, :w))
    ratio  = res400.envelope_smooth / res200.envelope_smooth
    @test 0.4 ≤ ratio ≤ 0.6          # first order on a smooth direction; from 100 to 200 the ratio is 0.83,
                                     # the switch cells Theorem 2(i) names still weighing at the coarser grid
    # The random-direction residuals (0.26 at 100, 0.26 and 0.20 at 200) are reported beside it and
    # asserted nowhere — of order one at every spacing, exactly as §8(a) says.
end

@testset "envelope_fake_news — the :tangent generator on T3: the `:dual` lane's `J`, the envelope residual reported, smoke tier (T = 20, 30 asset nodes)" begin
    hh, env, T = _efn_t3(30), (; r = 0.03, w = 1.0), 20
    kwargs = (inputs = (:r, :w), outputs = (:K_supplied,))
    pairs = ((:r, :K_supplied), (:w, :K_supplied))
    tan, report = envelope_fake_news(hh, env, T; kwargs..., compress = false, truncate = false, generator = :tangent)
    ssj = compute_fake_news_ssj(hh, env, T; mode = :dual, kwargs...)
    for p in pairs
        @test maximum(abs, tan[p] - ssj[p]) ≤ 1e-10 * max(1, maximum(abs, ssj[p]))
    end
    @test report.envelope_residual > 1e-4     # the §2(v) residual a block outside the envelope class fails: reported, not refused
    @test report.tangent_sweeps == 2 * (T - 2)
    @test report.sweeps == 2 + 2 * ceil(Int, T / 8) + 2 * (T - 2)   # identity and X-seeded sweeps, then one per sequence column
    @test report.kernel_applies == (T - 2) + 1
    @test_throws "not in the envelope class" envelope_fake_news(hh, env, T; kwargs...)
    enc = envelope_fake_news(hh, env, T; kwargs..., compress = false, truncate = false,
                             envelope_tol = 2 * report.envelope_residual)
    gaps = [maximum(abs, tan[p] - enc.J[p]) / max(1, maximum(abs, tan[p])) for p in pairs]
    @info "T3 at 30 nodes: the :tangent lane holds the `:dual` agreement at 1e-10; the `:envelope` route's relative gaps and its residual" gaps report.envelope_residual
    @test all(g > 1e-6 for g in gaps)          # the identity failure is not cosmetic on this grid
end

@testset "envelope_battery and envelope_fake_news — the Float32 T1, smoke tier (T = 20, 30 asset nodes)" begin
    env32, T = (; r = 0.03f0, w = 1.0f0), 20
    kwargs   = (inputs = (:r, :w), outputs = (:assets, :income_mean))
    J, report = envelope_fake_news(_efn_t1_f32(30), env32, T; kwargs...)
    # §1's Float32 defaults, not Float64's: `tol = 1.0f-4` is above `eps(Float32)`, and the run
    # returning at all says so — the Float64 `1e-8` would have been refused as narrower than eps.
    @test all(J[p] isa Matrix{Float32} for p in keys(J))
    @test report.envelope_residual isa Float32
    battery = try
        (envelope_battery(_efn_t1_f32(30), env32, 2; kwargs...), true)
    catch err
        (err, false)
    end
    val, returned = battery
    if returned
        @test maximum((val.phi_ones, val.phi_symmetry, val.phi_quadratic)) ≤ 1e-5   # §8: (b) at 1e-5
        @test eltype(val.envelope) === Float32 && typeof(val.envelope_smooth) === Float32 &&
              eltype(val.reciprocity[:r]) === Float32                               # nothing widened
    else
        @test occursin("Float32", sprint(showerror, val))   # §8's refusal, naming the precision
    end
end

@testset "envelope_battery and envelope_fake_news — §2's remaining refusals, one case each, 30 asset nodes" begin
    env = (; r = 0.03, w = 1.0)
    _, chain = _efn_savings_chain(30)

    y_grid, Θ = _efn_rouwenhorst(0.90, 0.20, 7)
    layout    = GriddedLayout(:wealth => GriddedContinuous(0.0, 1.0, 30), :income => Discrete(y_grid))
    regridded = MarkovStage(layout, resize_axis(layout, :income, 6);
                            axis = :income, transition_matrix = Θ'[1:6, :])
    @test_throws "same layout" envelope_battery(regridded, env, 2; inputs = (:r,))

    hh_by   = with_moments(_efn_savings_chain(30)[2]; assets = at_end(:wealth),
                           assets_by = at_end(:wealth; by = :income))
    @test_throws "array-valued" envelope_battery(hh_by, env, 2; inputs = (:r, :w), outputs = (:assets_by,))

    _, chain  = _efn_savings_chain(30)
    A         = axis_grid(end_layout(chain), :wealth)
    hard      = ArgmaxStage(end_layout(chain); axis = :wealth,
                            reward = repeat(reshape(A, :, 1), 1, length(A)))
    wrong     = with_moments(chain ∘ hard; assets = at_end(:wealth), income_mean = at_start(:income))
    @test_throws "wrong_object" envelope_battery(wrong, env, 2; inputs = (:r, :w))

    @test_throws "not in the envelope class" envelope_fake_news(_efn_t3(100), env, 2; inputs = (:r, :w))
end
