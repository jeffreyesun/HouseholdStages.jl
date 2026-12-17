using Test
using HouseholdStages
using HouseholdStages: refill!

# ScalarField — the scalar-per-base-point (broadcast) sibling of the matrix heterogeneity field. A
# source (scalar / array / FromEnv / dep-closure) materialises to a broadcastable that the stage
# applies with any op. The field holds its own source and refills itself: env-independent ⇒
# filled once at construction; env-dependent ⇒ refilled by `refill!(sf, env)` when `env` differs
# from the one it last filled at, or when the caller forces it with `env_changed = true`.

@testset "ScalarField — scalar broadcasts as itself" begin
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]), :income => Discrete([1.0, 2.0]))
    sf = ScalarField(2.5, layout)
    @test sf.data == 2.5
    V = zeros(3, 2)
    @test V .+ sf.data == fill(2.5, 3, 2)
end

@testset "ScalarField — precomputed full array used as-is" begin
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0]), :income => Discrete([1.0, 2.0]))
    arr = [10.0 20.0; 30.0 40.0]
    sf  = ScalarField(arr, layout)
    @test sf.data === arr
end

@testset "ScalarField — FromEnv resolves from env" begin
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0]))
    sf = ScalarField(FromEnv(:b), layout)
    refill!(sf, (; b = 7.0))
    @test sf.data == 7.0
    refill!(sf, (; b = -3.0))                                # env change re-resolves
    @test sf.data == -3.0
end

@testset "ScalarField — declared-dep closure broadcasts over the non-dep axes" begin
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]),
                           :income => Discrete([10.0, 20.0]))
    # varies along income only ⇒ an array of size (1, n_income), broadcasting over wealth
    src = (; income, env) -> income * env.r
    sf  = ScalarField(src, layout)
    refill!(sf, (; r = 0.5))
    m = sf.data
    @test size(m) == (1, 2)                                  # full rank: size 1 off the dep axis
    V = zeros(3, 2)
    @test (V .+ m) == [5.0 10.0; 5.0 10.0; 5.0 10.0]         # 10·0.5 over wealth, 20·0.5 over wealth
end

@testset "ScalarField — zero-axis (env-only) closure broadcasts as a scalar" begin
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]), :income => Discrete([1.0, 2.0]))
    src = (; env) -> 3.0 * env.k                              # declares only :env ⇒ no axis deps
    sf  = ScalarField(src, layout)
    refill!(sf, (; k = 2.0))
    m = sf.data
    @test all(m .== 6.0)
    @test (zeros(3, 2) .+ m) == fill(6.0, 3, 2)              # broadcasts across the whole grid
end

@testset "ScalarField — refill policy: the env it last filled at, and the override" begin
    # Env-DEPENDENT field: refills when the env differs from the one it last filled at; `env_changed`
    # overrides that, `true` forcing the fill and `false` skipping it.
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0]))
    calls = Ref(0)
    src = (; wealth, env) -> (calls[] += 1; wealth + env.k)
    sf  = ScalarField(src, layout)
    @test calls[] == 0                                       # env-dependent ⇒ NaN at construction, not filled
    refill!(sf, (; k = 1.0)); c1 = calls[]
    @test c1 > 0
    refill!(sf, (; k = 1.0))                                 # the env it was filled at ⇒ skip
    @test calls[] == c1
    refill!(sf, (; k = 1.0); env_changed = true)             # forced ⇒ refill
    @test calls[] > c1
    c2 = calls[]
    refill!(sf, (; k = 1.0); env_changed = false)            # caller asserts env unchanged ⇒ skip
    @test calls[] == c2
    refill!(sf, (; k = 2.0))                                 # env changed ⇒ refill
    @test calls[] > c2
end

@testset "ScalarField — env-independent field fills once at construction, never refills" begin
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]))
    calls = Ref(0)
    src = (; wealth) -> (calls[] += 1; 2.0 * wealth)         # no :env ⇒ env-independent
    sf  = ScalarField(src, layout)
    c1 = calls[]
    @test c1 > 0                                             # filled eagerly at construction
    @test vec(sf.data) == [0.0, 2.0, 4.0]
    refill!(sf, nothing; env_changed = true)                 # env-independent ⇒ never refills
    @test calls[] == c1
    refill!(sf, nothing; env_changed = false)
    @test calls[] == c1
end

# The fill #
#----------#
# A dep closure's buffer is filled by broadcasting the closure over the field's grids — each dep
# axis's grid laid at the buffer's rank, carrying its own length on its own position and 1 elsewhere
# — so the values are computed where the buffer lives on either backing. Relocation moves the grids
# with the buffer, and nothing about the fill depends on the backing they land on. A source that
# cannot cross into a kernel by value is broadcast on the host and copied across.
#
# The two paths are separate code, so their agreement is asserted at the package's ~1e-12 bar rather
# than bit-for-bit: the compiler may contract an FMA in one body and not the other, and the routine
# gate runs at `-O0` where the release gate runs at `-O2`.

module ScalarFillTest

using Test
using Adapt
using ForwardDiff
using Logging
using HouseholdStages

const HS = HouseholdStages

# A backing that is an `AbstractArray` and not an `Array`, so a relocated field takes the
# off-host branch. It copies rather than crossing a device boundary, which makes the moved grids
# observable by object identity.
struct Standin{T, N, A<:AbstractArray{T, N}} <: AbstractArray{T, N}
    data :: A
end
Base.size(x::Standin)                                       = size(x.data)
Base.getindex(x::Standin, i...)                             = getindex(x.data, i...)
Base.setindex!(x::Standin, v, i...)                         = setindex!(x.data, v, i...)
Base.similar(x::Standin, ::Type{T}, dims::Dims) where {T}   = Standin(similar(x.data, T, dims))
Adapt.adapt_storage(::Type{Standin}, x::AbstractArray)      = Standin(copy(x))
Adapt.adapt_storage(::Type{Standin}, x::Standin)            = x

"The values an independent per-combination loop writes for `source`, at the buffer's full-rank shape."
function reference_fill(source, layout, deps, env, ::Type{T} = Float64) where {T}
    names  = HS.axisnames(layout)
    buffer = Array{T}(undef, ntuple(d -> names[d] in deps ? HS._axis_size(layout, names[d]) : 1, length(names)))
    grids  = map(a -> collect(axis_grid(layout, a)), deps)
    for ci in CartesianIndices(map(length, grids))
        combo = NamedTuple{deps}(map(getindex, grids, Tuple(ci)))
        idx   = ntuple(d -> names[d] in deps ? ci[findfirst(==(names[d]), deps)] : 1, length(names))
        buffer[idx...] = source(; combo..., env)
    end
    return buffer
end

"The field's buffer refilled."
refill!(sf, env) = (HS._fill!(sf, env); sf.data)

@testset "ScalarField — the broadcast fill matches a per-combination reference at every rank" begin
    layout = GriddedLayout(:wealth => GriddedContinuous(range(0.0, 4.0; length = 7)),
                           :income => Discrete([0.5, 1.5, 2.5]),
                           :h      => Discrete([1, 2]))
    env = (; r = 0.04, w = 1.2)
    cases = (("rank 0", (; env) -> 3.0 * env.r,                     ()),
             ("rank 1", (; income, env) -> income * env.w,          (:income,)),
             ("rank 2", (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income,
                                                                    (:wealth, :income)),
             ("rank 3", (; wealth, income, h, env) -> (1 + env.r) * wealth + env.w * income + h,
                                                                    (:wealth, :income, :h)))
    for (name, src, deps) in cases
        @testset "$name" begin
            sf = ScalarField(src, layout)
            @test keys(sf.grids) === deps
            @test refill!(sf, env) ≈ reference_fill(src, layout, deps, env) rtol = 1e-12
        end
    end
end

@testset "ScalarField — what crosses into a kernel by value" begin
    @test HS._crosses(2.5)
    @test HS._crosses([1.0, 2.0])                            # relocation puts it where the buffer is
    @test HS._crosses((; r = 0.04, q = [1.0, 2.0]))
    @test HS._crosses((; outer = (; q = [1.0, 2.0])))
    @test !HS._crosses("abc")                                # `eltype(String)` is isbits; the String is not
    @test !HS._crosses((; tag = "abc"))
    @test !HS._crosses((; outer = (; tags = [:a, :b])))      # a one-level eltype test never sees it
    @test !HS._crosses([:a, :b])
end

@testset "ScalarField — a source that cannot cross into a kernel still fills" begin
    # A `Symbol` dep axis has no device form, and a closure's captures do not relocate. Both keep
    # filling — on a host buffer the broadcast is already where it belongs.
    tags = GriddedLayout(:tag => Discrete([:low, :high]))
    by_tag = (; tag) -> tag === :low ? 1.0 : 2.0
    sf_tag = ScalarField(by_tag, tags)
    @test !HS._crosses(only(values(sf_tag.grids)))
    @test vec(sf_tag.data) == [1.0, 2.0]

    locs = GriddedLayout(:loc => Discrete([1, 2, 3]))
    held = [4.0, 5.0, 6.0]
    captured = let h = held; (; loc) -> h[loc]; end
    sf_cap = ScalarField(captured, locs)
    @test !HS._crosses(sf_cap.source)
    @test vec(sf_cap.data) == held

    # An `env` that does not cross by value fills all the same.
    reads = (; loc, env) -> env.q[loc] + (env.tag === "x" ? 0.0 : 1.0)
    sf_env = ScalarField(reads, locs)
    @test !HS._crosses((; q = [1.0, 2.0, 3.0], tag = "x"))
    @test vec(refill!(sf_env, (; q = [1.0, 2.0, 3.0], tag = "x"))) == [1.0, 2.0, 3.0]
end

@testset "ScalarField — an integer axis and a lazy dep grid fill through the broadcast" begin
    layout = GriddedLayout(:i => Discrete(1:4))
    src    = (; i, env) -> 2.0 * i + env.b
    sf     = ScalarField(src, layout)
    @test eltype(only(values(sf.grids))) === Int
    @test vec(refill!(sf, (; b = 1.0))) == [3.0, 5.0, 7.0, 9.0]
end

@testset "ScalarField — the grids move with the buffer" begin
    # A relocated field refills from grids on its own backing: fresh objects at the same rank,
    # carrying the same values, and the refill agrees with the host's.
    wide   = GriddedLayout(:a => Discrete(collect(1.0:8.0)), :z => Discrete(collect(1:1024)))
    src    = (; a, z, env) -> a * env.k + z
    sf     = ScalarField(src, wide)
    env    = (; k = 0.5)
    refill!(sf, env)

    moved = adapt(HS.MoveTo(Standin), sf)
    @test keys(moved.grids) === (:a, :z)
    @test map(ndims, values(moved.grids)) == (2, 2)
    @test all(map((g, h) -> vec(g) == vec(h), values(moved.grids), values(sf.grids)))
    @test all(map((g, h) -> g !== h, values(moved.grids), values(sf.grids)))   # fresh objects
    @test collect(refill!(moved, env)) ≈ sf.data rtol = 1e-12

    # A single dep axis, whose grid keeps its layout-rank lay on either backing.
    thin  = GriddedLayout(:a => Discrete(collect(1:64)))
    sfl   = ScalarField((; a, env) -> a * env.k, thin)
    refill!(sfl, env)
    lifted = adapt(HS.MoveTo(Standin), sfl)
    @test map(ndims, values(lifted.grids)) == (1,)
    @test collect(refill!(lifted, env)) ≈ sfl.data rtol = 1e-12
end

@testset "ScalarField — a Dual reaching a plain buffer raises Julia's own conversion error" begin
    # The guard is the buffer's eltype: a `Dual` pushed through `env` into a stage built at a plain
    # eltype cannot be converted, on either path. `lift_jacobian(stage)` is what rebuilds it.
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]))
    dual   = ForwardDiff.Dual{:t}(1.5, 1.0)
    sf     = ScalarField((; wealth, env) -> wealth * env.c, layout)
    held   = [1.0, 2.0, 3.0]
    capped = ScalarField(let h = held; (; wealth, env) -> h[1] * wealth * env.c; end, layout)
    @test_throws "no method matching Float64" refill!(sf, (; c = dual))
    @test_throws "no method matching Float64" refill!(capped, (; c = dual))

    # A source inferring `Union{Float64, Dual}` raises on the cell that returns the `Dual`.
    branchy = ScalarField((; wealth, env) -> wealth > 0.5 ? wealth * env.c : 0.0, layout)
    @test_throws "no method matching Float64" refill!(branchy, (; c = dual))

    # A constant is converted at construction, where the same error is raised.
    @test_throws "no method matching Float64" ScalarField(dual, layout)
end

@testset "ScalarField — a throwing source raises its own error" begin
    # The broadcast runs the user's closure, so what it raises is what reaches the author, on a
    # host buffer and on one living off the host alike.
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0]))
    boom   = (; wealth) -> error("boom at $(wealth)")
    raised(f) = try (f(); "") catch err; sprint(showerror, err) end
    @test occursin("boom at", raised(() -> ScalarField(boom, layout)))

    # An env-reading source is left unfilled at construction, so the relocated field is the one
    # whose fill runs off the host.
    off_host = adapt(HS.MoveTo(Standin), ScalarField((; wealth, env) -> error("boom at $(wealth + env.k)"), layout))
    @test occursin("boom at", raised(() -> refill!(off_host, (; k = 1.0))))
end

@testset "ScalarField — the closure behind a source is named for a warning" begin
    # A user closure is named by where its author wrote it; a package-built payload answers `nothing`
    # to `_dep_closure` by design.
    user_fn = (; wealth) -> wealth
    @test HS._dep_closure(HS.Source{:scalar}(user_fn)) === user_fn
    @test HS._dep_closure(HS.Source{:scalar}(HS.RuntimePayload{(:wealth,), false}(nt -> nt.wealth))) === nothing
    @test occursin(":", HS._closure_site(user_fn))
end

@testset "ScalarField — a fill staged through the host warns once per buffer" begin
    # The warning is for a buffer living off the host that fills on the host; a host-only workflow
    # and a source that crosses say nothing. The once-per-buffer limit is the logger's state, so the
    # calls share one logger.
    tags   = GriddedLayout(:tag => Discrete([:low, :high]))
    by_tag = (; tag) -> tag === :low ? 1.0 : 2.0
    first_field  = adapt(HS.MoveTo(Standin), ScalarField(by_tag, tags))
    second_field = adapt(HS.MoveTo(Standin), ScalarField(by_tag, tags))

    logger = Test.TestLogger()
    Logging.with_logger(logger) do
        HS._fill!(first_field, nothing); HS._fill!(first_field, nothing); HS._fill!(second_field, nothing)
    end
    warnings = filter(r -> r.level == Logging.Warn, logger.logs)
    @test length(warnings) == 2                              # one per buffer, not one per fill
    @test occursin("on the host and copies it across", first(warnings).message)
    @test collect(first_field.data) == [1.0, 2.0]            # and the fill itself is right

    # The same source on a host buffer, and a crossing source off the host, say nothing.
    quiet  = Test.TestLogger()
    host   = ScalarField(by_tag, tags)
    lay    = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0]))
    moved  = adapt(HS.MoveTo(Standin), ScalarField((; wealth, env) -> wealth * env.k, lay))
    Logging.with_logger(quiet) do
        HS._fill!(host, nothing)
        HS._fill!(moved, (; k = 2.0))
    end
    @test isempty(filter(r -> r.level == Logging.Warn, quiet.logs))
end

end # module ScalarFillTest
