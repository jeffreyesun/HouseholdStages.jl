using Test
using HouseholdStages
using HouseholdStages: reads_env, Source, refill!, fields, Unfilled
using Adapt, ForwardDiff

# The refill policy. A field whose source reads no env is filled once at construction. One whose
# source reads env is NaN-filled at allocation, filled on its first `backward!`, and refilled on a
# later one only when what it reads of env differs, by type or `isequal` value, from the copy it kept
# at its last fill. `env_changed = true` forces the fill; `false` skips it on a field that has filled
# before. The correctness risk is a stale field — a wrong answer, not a crash — so the equivalence,
# stale-detection and derived-refill tests below are the load-bearing coverage.

@testset "refill policy — env-dependence classification" begin
    @test reads_env(Source{:matrix}([1.0 2.0; 3.0 4.0])) == false              # constant matrix: fill once, ever
    @test reads_env(Source{:matrix}((; env) -> [1.0 0.0; 0.0 1.0])) == true     # env-declaring closure
    @test reads_env(Source{:matrix}((; income) -> [1.0 0.0; 0.0 1.0])) == false # dep-only closure, no env
    @test reads_env(Source{:matrix}(FromEnv(:k))) == true                       # FromEnv
end

@testset "refill policy — field memoization classification" begin
    # Argmax: an env-dependent reward leaves its field NaN for `refill!`; a constant is filled
    # at build and holds the reward it was built from.
    klay   = GriddedLayout(:k => GriddedContinuous([0.0, 1.0, 2.0, 3.0]))
    U      = [i == j ? 0.0 : -Inf for i in 1:4, j in 1:4]
    a_env  = ArgmaxStage(klay; reward = (; env) -> [i == j ? Float64(env.b) : -Inf for i in 1:4, j in 1:4],
                         axis = :k)
    a_cons = ArgmaxStage(klay; reward = U, axis = :k)
    @test reads_env(a_env.scratch.U.source)  == true
    @test all(isnan, a_env.scratch.U.data)
    @test reads_env(a_cons.scratch.U.source) == false
    @test a_cons.scratch.U.data == U

    # Logit: the `ε`-baked field is env-dependent iff the cost reads env OR `ε` is FromEnv.
    alay = GriddedLayout(:a => Discrete([1, 2]))
    C    = [0.0 0.5; 0.5 0.0]
    lo_env  = LogitChoiceStage(alay; axis = :a, cost_matrix = C, ε = FromEnv(:eps))
    lo_cons = LogitChoiceStage(alay; axis = :a, cost_matrix = C, ε = 1.0)
    @test reads_env(lo_env.kernel.eψC.field.source)  == true
    @test all(isnan, lo_env.kernel.eψC.field.data)
    @test reads_env(lo_cons.kernel.eψC.field.source) == false
    @test lo_cons.kernel.eψC.field.data ≈ exp.(.-permutedims(C))   # eψC = exp(−Cᵀ/ε)

    # Markov: `reads_env` answers from the source's own type parameter, so a
    # CONSTANT transition matrix is env-INDEPENDENT (its `K = Tᵀ` is seated once at construction); an
    # env-reading transition closure stays env-dependent (refilled when its env changes).
    zlay = GriddedLayout(:z => Discrete([1, 2]))
    Tz   = [0.9 0.1; 0.2 0.8]
    @test reads_env(MarkovStage(zlay; axis = :z, transition_matrix = Tz).kernel.field.source) == false
    @test MarkovStage(zlay; axis = :z, transition_matrix = Tz).kernel.field.data == Tz
    @test reads_env(MarkovStage(zlay; axis = :z,
              transition_matrix = (; env) -> [env.a (1 - env.a); 0.2 0.8]).kernel.field.source) == true
end

# Run a fixed-env `backward!` loop two ways and collect the full V trajectory: `force` refills on
# every iteration, otherwise the default derives the refill and skips every one after the first.
# Each `backward!` returns the stage's reused buffer, so we `copy`.
function _refill_trajectory(stage, V0, env, n; force::Bool)
    traj = Vector{typeof(V0)}()
    V = copy(V0)
    for i in 1:n
        V  = copy(backward!(stage, V, env; env_changed = force ? true : nothing))
        push!(traj, V)
    end
    return traj
end

@testset "refill policy — fixed-env loop is bit-for-bit identical" begin
    # One fixture per env-dependent field that skips a refill at an unchanged env: the argmax reward,
    # and the logit cost with `ε` baked into it.
    klay   = GriddedLayout(:k => GriddedContinuous([0.0, 1.0, 2.0, 3.0]))
    reward = (; env) -> [i == j ? Float64(env.b) : -Inf for i in 1:4, j in 1:4]
    alay   = GriddedLayout(:a => Discrete([1, 2]))
    C      = [0.0 0.5; 0.5 0.0]
    cases  = ((name = "Argmax reward",
               mk   = () -> ArgmaxStage(klay; reward = reward, axis = :k),
               env  = (b = 2.0,), V0 = Float64[0.1, 0.2, 0.3, 0.4]),
              (name = "Logit ε-baked cost",
               mk   = () -> LogitChoiceStage(alay; axis = :a, cost_matrix = C, ε = FromEnv(:eps)),
               env  = (eps = 0.7,), V0 = Float64[0.0, 1.0]))

    for case in cases
        @testset "$(case.name)" begin
            all_true = _refill_trajectory(case.mk(), case.V0, case.env, 6; force = true)
            skipped  = _refill_trajectory(case.mk(), case.V0, case.env, 6; force = false)
            @test all_true == skipped   # `==`, not `≈`: skipping a redundant refill must not perturb a bit
        end
    end
end

@testset "refill policy — stale-field detection (the override controls refresh)" begin
    # Priming at env A then running env B refills at B by default. Passing `env_changed = false` at B
    # wrongly asserts env unchanged, so the field stays at A's value — a different (stale) answer.
    # Proves the override drives the refill and that a mis-primed stale field would be caught.
    klay   = GriddedLayout(:k => GriddedContinuous([0.0, 1.0, 2.0, 3.0]))
    reward = (; env) -> [i == j ? Float64(env.b) : -Inf for i in 1:4, j in 1:4]   # V_start = b .+ V_end
    mk()   = ArgmaxStage(klay; reward = reward, axis = :k)

    A, B  = (b = 1.0,), (b = 5.0,)
    V_end = zeros(4)

    s_correct = mk()
    backward!(s_correct, V_end, A)                                      # prime the field at A
    V_correct = copy(backward!(s_correct, V_end, B))                    # env changed ⇒ refill at B

    s_stale = mk()
    backward!(s_stale, V_end, A)                                        # prime the field at A
    V_stale = copy(backward!(s_stale, V_end, B; env_changed = false))   # WRONG: skip ⇒ A's field reused

    @test V_correct != V_stale          # the override genuinely controls the refresh
    @test V_correct == fill(5.0, 4)     # B's reward refilled (b = 5)
    @test V_stale   == fill(1.0, 4)     # A's reward (b = 1) silently reused — the bug a wrong `false` causes

    # The same stale check on the logit cost field.
    alay = GriddedLayout(:a => Discrete([1, 2]))
    C    = [0.0 0.5; 0.5 0.0]
    lo() = LogitChoiceStage(alay; axis = :a, cost_matrix = C, ε = FromEnv(:eps))
    Vl   = Float64[0.0, 1.0]

    l_correct = lo(); backward!(l_correct, Vl, (eps = 0.7,))
    Vl_correct = copy(backward!(l_correct, Vl, (eps = 1.8,)))
    l_stale = lo(); backward!(l_stale, Vl, (eps = 0.7,))
    Vl_stale = copy(backward!(l_stale, Vl, (eps = 1.8,); env_changed = false))
    @test Vl_correct != Vl_stale
end

# A fill carries the source's own type, the dep names and its env-dependence in the type domain, so
# it costs its blocks and nothing per cell. The bounds below are that property, not a timing, and
# each guards one named mechanism of it — every figure is at `-O0`, the level the routine gate runs
# at. The sweeps pass `env_changed = true`, since at an unchanged env they would measure no fill:
#
#   cellwise fill, in place               0 <   1 000  — `CellFill`'s `source::S`: a wrapper that widened
#                                                        the source per call would re-box every fill
#   cellwise fill, host-only source       0 <   1 000  — a capture the kernel cannot take by value keeps
#                                                        the broadcast on the host, which on a host
#                                                        buffer is the one it would have run anyway
#   blockwise fill, forced           57 680 <  64 000  — one 2×2 block per dep combination is the floor;
#                                                        widening the source would multiply it out
#   cellwise pairwise fill                0 <   1 000  — a pairwise payoff fills cellwise from its own
#                                                        grids, with no host block per combination
#   CS sweep, fill forced                16 <   4 000  — one face-sized reward matrix, no per-cell boxing
#   exit composite, fill forced     141 680 < 160 000  — the hazard payload's name tuple is a type
#                                                        parameter; selecting the combination from a
#                                                        runtime tuple would box once per dep combination

@testset "refill — a fill allocates its blocks and nothing per cell" begin
    n      = 100
    layout = GriddedLayout(:wealth => GriddedContinuous(range(0.0, 4.0; length = n)), :income => Discrete([0.5, 1.5]))
    dest   = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income
    sf     = HouseholdStages.ScalarField(dest, layout, Float64)
    env    = (r = 0.04, w = 1.2)
    seat() = HouseholdStages._fill!(sf, env)
    seat()                                              # compile before measuring
    @test (@allocated seat()) < 1_000                   # 200 dep-combinations, compact buffer preallocated

    # A capture the kernel cannot take by value keeps the broadcast on the host, which for a host
    # buffer is where it would have run anyway.
    held   = [1.0, 2.0]
    looped = let h = held; (; wealth, income, env) -> h[1] * (1 + env.r) * wealth + env.w * income; end
    sfl    = HouseholdStages.ScalarField(looped, layout, Float64)
    loop() = HouseholdStages._fill!(sfl, env)
    loop()
    @test !HouseholdStages._crosses(sfl.source)         # the capture cannot cross into a kernel
    @test (@allocated loop()) < 1_000

    # The source reaches the blockwise fill whole, which is where carrying it in the type domain
    # earns its keep; `ArgmaxStage` hands the reward source to the memoized field verbatim.
    nz     = 200
    zlay   = GriddedLayout(:z => Discrete([1, 2]), :wealth => GriddedContinuous(range(0.0, 4.0; length = nz)),
                           :income => Discrete([0.5, 1.5]))
    am     = ArgmaxStage(zlay; axis = :z, reward = (; wealth, income, env) -> [0.0 (-wealth * env.ρ); (income - 1.0) 0.0])
    Vz     = zeros(2, nz, 2)
    faces() = backward!(am, Vz, (ρ = 1.0,); env_changed = true)
    faces()
    @test (@allocated faces()) < 64_000                 # a forced fill: 400 dep-combinations, one 2×2 block each

    # A pairwise reward over the same dep axes fills cellwise from its own grids, with no host
    # block per combination.
    pw      = HouseholdStages.matrix_field(Float64, zlay, zlay, :z, Source{:matrix}(
                  (; before, after, wealth, income, env) -> -abs(after - before) + 0.1 * wealth * income * env.ρ))
    op_fill() = HouseholdStages._fill!(pw, (ρ = 1.0,))
    op_fill()
    @test keys(pw.grids) === (:after, :before, :wealth, :income)   # the pairwise fill reads all four
    @test (@allocated op_fill()) < 1_000

    m      = 60
    wlay   = GriddedLayout(:wealth => GriddedContinuous(range(0.1, 6.0; length = m)))
    cs     = ConsumptionSavingsStage(wlay; β = 0.96, utility = (; c, env) -> log(c) + env.r, axis = :wealth)
    V      = zeros(m)
    sweep() = backward!(cs, V, (r = 0.04,); env_changed = true)
    sweep()
    @test (@allocated sweep()) < 4_000                  # a forced fill: one face-sized reward matrix, no per-cell boxing

    # The exit composite's hazard payload evaluates the survival source inside a matrix `Source`, so
    # a payload that selected its combination from a runtime name tuple shows up here.
    xlay   = GriddedLayout(:wealth => GriddedContinuous(range(0.0, 4.0; length = nz)),
                           :income => Discrete([0.5, 1.5]), :exiting => Discrete([1]))
    xchain = ExogenousExit(xlay; bequest = 0.0,
                           survival = (; wealth, income, env) -> 0.99 - 0.001 * wealth * income * env.δ)
    Vx     = zeros(nz, 2, 1)
    leave() = backward!(xchain, Vx, (δ = 1.0,); env_changed = true)
    leave()
    @test (@allocated leave()) < 160_000                # a forced fill: 400 dep-combinations through two source wrappers
end

struct CopyTo end
Adapt.adapt_storage(::CopyTo, x::AbstractArray) = copy(x)

@testset "refill derived from the last fill" begin
    lay   = GriddedLayout(:wealth => GriddedContinuous([1.0, 2.0, 3.0]))
    calls = Ref(0)
    mk()  = UtilityStage(lay; utility = (; wealth, env) -> (calls[] += 1; wealth * env.k[1] + env.b))
    s, V  = mk(), zeros(3)
    env   = (; k = [2.0], b = 1.0)
    backward!(s, V, env); c = calls[]
    @test copy(backward!(s, V, env)) == [3.0, 5.0, 7.0] && calls[] == c        # unchanged ⇒ nothing refills
    backward!(s, V, (; k = [2.0], b = 2.0)); @test calls[] > c                   # changed ⇒ refills
    c = calls[]; env2 = (; k = [2.0], b = 2.0)
    backward!(s, V, env2); @test calls[] == c                                    # equal by value, a new object
    env2.k[1] = 4.0                                                              # mutated in place
    @test copy(backward!(s, V, env2)) == [6.0, 10.0, 14.0] && calls[] > c
    c = calls[]; backward!(s, V, (; k = [9.0], b = 0.0); env_changed = false); @test calls[] == c   # false suppresses
    backward!(s, V, env2; env_changed = true); @test calls[] > c                 # true forces

    # `false` on a field that has never filled fills it.
    @test copy(backward!(mk(), V, env2; env_changed = false)) == [6.0, 10.0, 14.0]

    # FromEnv reads only its key: another key moving refills nothing, and under `false` a missing key
    # is never looked up.
    u = UtilityStage(lay; utility = FromEnv(:P))
    backward!(u, V, (; P = [1.0, 2.0, 3.0], q = 1.0))
    @test !refill!(only(fields(u)), (; P = [1.0, 2.0, 3.0], q = 5.0))
    @test !refill!(only(fields(u)), (; q = 5.0); env_changed = false)

    # A fill that throws leaves the field unfilled, so the env it last filled at refills it.
    t = UtilityStage(lay; utility = (; wealth, env) -> env.fail ? error("fill failed") : wealth * env.b)
    backward!(t, V, (; b = 1.0, fail = false))
    @test_throws ErrorException backward!(t, V, (; b = 2.0, fail = true))
    @test only(fields(t)).filled_at isa Unfilled
    @test copy(backward!(t, V, (; b = 1.0, fail = false))) == [1.0, 2.0, 3.0]

    # Relocation, retyping and lifting each start unfilled and fill on first use.
    backward!(s, V, env2)
    for r in (to_device(s, CopyTo()), with_eltype(s, Float64), with_precision(s, Float32), lift_jacobian(s))
        @test all(f -> f.filled_at isa Unfilled, fields(r))
        c = calls[]; backward!(r, zeros(eltype(V_start_buffer(r)), 3), env2); @test calls[] > c
    end

    # A Dual env refills on its partials and its type, never on value alone.
    d  = lift_jacobian(s); TD = eltype(V_start_buffer(d)); Vd = zeros(TD, 3)
    backward!(d, Vd, (; k = [2.0], b = 1.0)); c = calls[]
    backward!(d, Vd, (; k = [2.0], b = TD(1.0))); @test calls[] > c              # Float → zero-partial Dual
    c = calls[]; backward!(d, Vd, (; k = [2.0], b = TD(1.0, ForwardDiff.Partials((1.0,))))); @test calls[] > c

    # The skip at an unchanged env costs a comparison, not a fill.
    skip() = backward!(s, V, env2)
    skip(); skip()
    @test (@allocated skip()) < 100                     # 32 at `-O0`: the comparison through the untyped record
end

@testset "refill — a reseat that throws leaves the stage to refill and reseat again" begin
    # `MixingStage` refuses a `K_A` whose column does not sum to 1 when it reseats; the refusal must
    # recur at the same env rather than the second sweep solving on the refused fill.
    lay  = GriddedLayout(:x => Discrete([1.0, 2.0, 3.0]))
    good = [0.9 0.1 0.0; 0.1 0.8 0.1; 0.0 0.1 0.9]
    bad  = [0.9 0.9 0.0; 0.1 0.8 0.1; 0.0 0.1 0.9]                   # column 2 sums to 1.8
    m    = MixingStage(lay; axis = :x, K_A = (; env) -> env.KA,
                       K_B = [0.4 0.3 0.2; 0.4 0.4 0.4; 0.2 0.3 0.4], cost_scale = 1.0)
    V    = [0.0, 1.0, 2.0]
    V_good = copy(backward!(m, V, (; KA = good)))
    @test_throws Exception backward!(m, V, (; KA = bad))
    @test all(f -> f.filled_at isa Unfilled, fields(m))
    @test_throws Exception backward!(m, V, (; KA = bad))              # refused again, not solved
    @test copy(backward!(m, V, (; KA = good))) == V_good
end
