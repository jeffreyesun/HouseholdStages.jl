using Test
using HouseholdStages

# Typed sources — the wrapper every user parameter passes through at spec construction. A `Source`
# reads the payload once — closure signature, `FromEnv`, or constant — and carries the declared names
# and env-dependence in the type domain, so a fill asks the type and never re-introspects. A pairwise
# matrix closure declares `before`/`after` beside its axes, and a fill reads them off their grids like
# any other axis. A stage that computes something of its own from a user closure hands over a
# `RuntimePayload` carrying the names it read, which is the one wrapper protocol.

const HS = HouseholdStages
using .HouseholdStages: Source, RuntimePayload, declared_names_env

scalar(x) = Source{:scalar}(x)
matrix(x) = Source{:matrix}(x)

LAYOUT = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]), :income => Discrete([10.0, 20.0]))

@testset "sources — classification into the type domain" begin
    s_const = scalar(2.5)
    @test s_const isa Source{:scalar, (), false, Float64}
    s_env   = scalar(FromEnv(:b))
    @test s_env isa Source{:scalar, (), true, FromEnv}
    s_fn    = scalar((; income, env) -> income * env.r)
    @test s_fn isa Source{:scalar, (:income,), true, <:Function}
    s_plain = scalar((; wealth) -> 2wealth)
    @test s_plain isa Source{:scalar, (:wealth,), false, <:Function}

    m_arr = matrix(ones(3, 3))
    @test m_arr isa Source{:matrix, (), false, Matrix{Float64}}
    @test HS.reads_env(s_const) == false && HS.reads_env(s_env) == true &&
          HS.reads_env(s_fn) == true && HS.reads_env(s_plain) == false
end

@testset "sources — wrapping is idempotent" begin
    s = scalar((; income) -> income)
    @test scalar(s) === s
    m = matrix(ones(2, 2))
    @test matrix(m) === m
end

@testset "sources — closures are refused by name" begin
    # Julia merges keyword-only method definitions into one method, so the multi-method shape that
    # reaches a source arrives as positional methods — refused either way.
    multim(x::Int)     = 1.0
    multim(x::Float64) = 2.0
    @test_throws "positional arguments" scalar(multim)
    @test_throws "slurps keyword args" scalar((; kwargs...) -> 1.0)
    @test_throws "positional arguments" scalar((b, a) -> b - a)
    @test_throws "positional arguments" matrix((b; env) -> ones(2, 2))
end

@testset "sources — evaluate dispatches on the payload through the wrapper" begin
    @test HS.evaluate(scalar(2.5), (;), nothing) == 2.5
    @test HS.evaluate(scalar(FromEnv(:b)), (;), (b = 7.0,)) == 7.0
    f  = scalar((; income, env) -> income * env.r)
    @test HS.evaluate(f, (income = 10.0,), (r = 0.5,)) == 5.0
end

@testset "sources — a stage's own payload declares its names through `RuntimePayload`" begin
    # The one wrapper protocol: a stage constructor reads the user closure's signature and hands the
    # names and the env flag to the payload's type, which the `Source` then reads like any other.
    utility     = (; c, z, env) -> log(c) + z * env.r
    names, envd = declared_names_env(utility; drop = (:c,), prefix = (:before, :after))
    @test (names, envd) === ((:before, :after, :z), true)

    payload = RuntimePayload{(names..., :env), envd}(nt -> log(nt.before - nt.after) + nt.z * nt.env.r)
    src     = matrix(payload)
    @test src isa Source{:matrix, (:before, :after, :z), true, <:RuntimePayload}
    @test HS.declared_names(src) === (:before, :after, :z) && HS.reads_env(src)
    @test HS.evaluate(src, (before = 3.0, after = 1.0, z = 4.0), (r = 0.5,)) ≈ log(2.0) + 2.0
    # A payload the package builds blames no user line, so a host fill names the stage, not a closure.
    @test HS._dep_closure(src) === nothing
end

@testset "sources — declared names check against the layout where one is known" begin
    good = scalar((; income, env) -> income * env.r)
    @test HS.declared_deps(good, LAYOUT) === (:income,)
    bad = scalar((; wage) -> wage)
    err = try (HS.declared_deps(bad, LAYOUT); nothing) catch e; sprint(showerror, e) end
    @test occursin("is not a layout axis", err)
    # `before`/`after` are reserved until seating: unseated, they name no axis.
    pair = matrix((; before, after) -> before - after)
    err2 = try (HS.declared_deps(pair, LAYOUT); nothing) catch e; sprint(showerror, e) end
    @test occursin("is not a layout axis", err2)

    # A reserved name is the caller's to resolve, so it passes the layout check and is not a dep.
    @test HS.declared_deps(scalar((; income, cell) -> income), LAYOUT; reserved = (:cell,)) === (:income,)
    @test HS.declared_deps(scalar(2.5), LAYOUT; reserved = (:cell,)) === ()
end

@testset "sources — env keys ride through the wrapper" begin
    @test env_keys(scalar(FromEnv(:β))) === (:β,)
    @test env_keys(scalar((; wealth, env) -> env.r * wealth)) === ()
    @test env_keys(2.5) === ()
    @test env_keys(FromEnv(:δ)) === (:δ,)
end

@testset "pairwise — the reserved names sit beside the axes and fill from their own grids" begin
    start = GriddedLayout(:z => Discrete([0.0, 1.0]), :income => Discrete([10.0, 20.0]))
    fin   = GriddedLayout(:z => Discrete([0.0, 0.5, 1.0]), :income => Discrete([10.0, 20.0]))
    src   = matrix((; before, after, income) -> -(after - before)^2 * income)
    @test src isa Source{:matrix, (:before, :after, :income), false}
    @test HS.declared_deps(src, start; reserved = (:before, :after)) === (:income,)

    # The field's grids carry `after` and `before` at dims 1-2 and the dep axis at dim 3.
    U = HS.matrix_field(Float64, start, fin, :z, src)
    @test keys(U.grids) === (:after, :before, :income)
    gb, ga = collect(axis_grid(start, :z)), collect(axis_grid(fin, :z))
    for (k, inc) in enumerate((10.0, 20.0))
        want = [-(ga[a] - gb[b])^2 * inc for a in eachindex(ga), b in eachindex(gb)]
        @test U.data[:, :, k] == want && size(U.data) == (3, 2, 2)
    end

    # An unseatable name is refused where the layout is known.
    bad = matrix((; before, after, wage) -> 0.0)
    @test_throws "is not a layout axis" HS.matrix_field(Float64, start, fin, :z, bad)
end

@testset "pairwise — an env-reading payoff carries env to every cell" begin
    lay  = GriddedLayout(:z => Discrete([0.0, 1.0]))
    src  = matrix((; before, after, env) -> -(after - before)^2 - env.κ)
    U    = HS.matrix_field(Float64, lay, lay, :z, src)
    HS._fill!(U, (κ = 0.5,))
    @test U.data == [-(a - b)^2 - 0.5 for a in 0.0:1.0, b in 0.0:1.0]
end

@testset "consumption payoff — c from before and after, masked where c ≤ 0" begin
    lay = GriddedLayout(:wealth => GriddedContinuous([1.0, 2.0]), :z => Discrete([1.0]))
    cs  = ConsumptionSavingsStage(lay; β = 0.96, axis = :wealth,
                                  utility = (; c, z, env) -> log(c) + z * env.r)
    src = first(HS.components(cs)).spec.reward       # the reward the stage seats, as it built it

    # Classification: the payoff reports `before`/`after` beside its utility's own axes; `c` is
    # supplied and drops out, env reads through.
    @test src isa Source{:matrix, (:before, :after, :z), true}
    @test HS.declared_deps(src, lay; reserved = (:before, :after)) === (:z,)
    @test HS.reads_env(src)

    U = HS.matrix_field(Float64, lay, lay, :wealth, src)
    HS._fill!(U, (r = 0.5,))
    @test U.data[1, 2, 1] ≈ log(1.0) + 0.5              # before 2.0 − after 1.0 ⇒ c = 1
    @test isinf(U.data[2, 1, 1]) && U.data[2, 1, 1] < 0 # c ≤ 0 masked
end
