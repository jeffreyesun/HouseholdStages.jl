using Test, HouseholdStages

# The nesting matrix: every way one composite can contain another, each built WITH A LAYOUT-CHANGING
# COMPONENT so the boundaries actually move inside the composite. Square factors hide the whole class
# of layout bugs this exercises, so no case here is square all the way down.
#
# Each case is built on both construction paths — bundled stages, and the spec plus the layouts the
# construction contract says the caller states — and the two must agree on their layouts and on both
# sweeps. The recursive contract's whole content lives on the spec path, so a case tested only from
# bundled stages is half tested.
#
# The construction-error battery at the foot pins one error per assert: the single-axis regrid
# invariant, chain adjacency, product uniformity, matrix-source shape, the two-layout form on a
# non-square chain, and `⊕` twice on one axis. Those errors need a literal matrix to compare shapes
# against; the last testset pins the same under-determined constructions built from `FromEnv` sources
# instead, where nothing is comparable at construction and the refusal lands at the first fill.
#
# Module-wrapped so the matrix's names don't clash with sibling test files' globals.

module NestingMatrixTests

using Test, HouseholdStages
using HouseholdStages: boundaries

const EXTENDED = "extended" in ARGS      # the tier `runtests.jl` selects, for the depth-3 case below

L     = GriddedLayout(:group => Discrete([1]), :x => Discrete([1.0, 2.0, 3.0]))
L_x1  = resize_axis(L, :x, 1)
L2    = grow_axis(L, :group, 2)
L2_x1 = grow_axis(L_x1, :group, 2)
L_g2  = GriddedLayout(:group => Discrete([1, 2]), :x => Discrete([1.0, 2.0, 3.0]))

# The two layout-changing primitives every case is built from: a `3 → 1` collapse and a `1 → 3` grow.
collapse(l = L)  = ForgetfulSumStage(l; axis=:x)
grow(l = L_x1, r = L) = MarkovStage(l, r; axis=:x, transition_matrix=fill(1 / 3, 3, 1))

"""
The interior of a chain whose own components are all primitive: the boundaries they sit between, and
an empty menu, `(;)`, for each of them.
"""
chain_interior(bounds::Tuple) =
    (boundaries = bounds, interiors = ntuple(_ -> (;), length(bounds) - 1))

"`bounds` with the `:group` axis moved onto level `k`, as a product rebuilding factor `k` moves them."
at_level(k, bounds) = map(l -> grow_axis(l, :group, k:k), bounds)

"a deterministic layout-shaped probe, distinct at every index so a permuted result differs."
probe(sz::Tuple) = reshape([sin(0.7k) for k in 1:prod(sz)], sz)

"""
Both sweeps on `stage`, each asserted to land on the layout its accessor names. The probes are
non-constant: every stage the matrix is built from maps a constant array to a constant one, so a
constant probe makes the two construction paths agree whatever each of them built.
"""
function round_trip(stage)
    V = backward!(stage, probe(layout_size(end_layout(stage))), NamedTuple())
    Λ = forward!(stage, probe(layout_size(start_layout(stage))))
    @test size(V) == layout_size(start_layout(stage))
    @test size(Λ) == layout_size(end_layout(stage))
    return (copy(V), copy(Λ))
end

"""
One nesting case: the bundled stage and its spec-path twin must report the same two layouts and
produce the same two sweeps.
"""
function nesting_case(bundled, from_spec; start_l, end_l)
    for s in (bundled, from_spec)
        @test start_layout(s) == start_l
        @test end_layout(s)   == end_l
    end
    @test round_trip(bundled) == round_trip(from_spec)
end

@testset "chain ∘ chain" begin
    ch = (IdentityStage(L) ∘ collapse()) ∘ (IdentityStage(L_x1) ∘ grow())
    @test boundaries(ch) == (L, L, L_x1, L_x1, L)
    nesting_case(ch, ChainStage(ch.spec, boundaries(ch)); start_l=L, end_l=L)
end

@testset "chain ⊕ chain" begin
    mkchain() = IdentityStage(L) ∘ collapse()
    p = mkchain() ⊕ mkchain()
    # Factor `k` sits at level `k` of the product axis throughout, its interior boundaries too (R6).
    at(k) = chain_interior(at_level(k, (L, L, L_x1)))
    @test interiors(p) == (at(1), at(2))
    nesting_case(p, ProductStage(p.spec, L2, L2_x1, interiors(p)); start_l=L2, end_l=L2_x1)
end

@testset "product ∘ product, and product ∘ primitive" begin
    # Whether the right operand is a product or a bare primitive spanning the same two layouts, the
    # chain reports the same boundaries and the same two sweeps.
    for right in (grow() ⊕ grow(), grow(L2_x1, L2))
        ch = (collapse() ⊕ collapse()) ∘ right
        @test boundaries(ch) == (L2, L2_x1, L2)
        nesting_case(ch, ChainStage(ch.spec, boundaries(ch)); start_l=L2, end_l=L2)
    end
end

@testset "chain containing ⊕" begin
    ch = IdentityStage(L2) ∘ (collapse() ⊕ collapse()) ∘ IdentityStage(L2_x1)
    @test boundaries(ch) == (L2, L2, L2_x1, L2_x1)
    nesting_case(ch, ChainStage(ch.spec, boundaries(ch)); start_l=L2, end_l=L2_x1)
end

@testset "chain ⊕ primitive" begin
    p = (IdentityStage(L) ∘ collapse()) ⊕ collapse()
    @test interiors(p) == (chain_interior((L, L, L_x1)), (;))
    nesting_case(p, ProductStage(p.spec, L2, L2_x1, interiors(p)); start_l=L2, end_l=L2_x1)
end

@testset "heterogeneous ⊕ — Markov ⊕ Identity, and a regridding pair of different specs" begin
    P = fill(1 / 3, 3, 3)
    p = MarkovStage(L; axis=:x, transition_matrix=P) ⊕ IdentityStage(L)
    nesting_case(p, ProductStage(p.spec, L2, L2); start_l=L2, end_l=L2)

    # The same heterogeneity with both factors regridding: a Markov collapse beside a ForgetfulSum.
    q = MarkovStage(L, L_x1; axis=:x, transition_matrix=ones(1, 3)) ⊕ collapse()
    nesting_case(q, ProductStage(q.spec, L2, L2_x1); start_l=L2, end_l=L2_x1)
end

@testset "product over a chain whose interior regrids — the `replicate_across` shape" begin
    # The factor chain is size-1 on `:x` at BOTH ends and visits size 3 inside, so its interior is
    # exactly what the product cannot determine from its own two layouts.
    inner() = ChainStage((grow(), collapse()))
    @test boundaries(inner()) == (L_x1, L, L_x1)

    p = replicate_across(inner(), :group, 3)
    start_l = grow_axis(L_x1, :group, 3)
    @test interiors(p) == ntuple(k -> chain_interior(at_level(k, (L_x1, L, L_x1))), 3)
    nesting_case(p, ProductStage(p.spec, start_l, start_l, interiors(p)); start_l, end_l=start_l)

    # `replicate_across` is handed ONE object N times; the factors must be N independent rebuilds,
    # each at its own level of the product axis, interior boundaries included (R6).
    comps = p.buffer.components
    @test length(comps) == 3
    @test comps[1] !== comps[2] !== comps[3]
    @test all(k -> boundaries(comps[k]) == at_level(k, (L_x1, L, L_x1)), 1:3)
end

@testset "a chain that regrids the PRODUCT axis inside — stated directly, and as a factor" begin
    # The interior the caller states is the one that is built: `bundle` splices it between the two
    # ends it is given and moves nothing. The product's rebuild does move the factor onto its level,
    # but only where the factor carries the product axis at its own size — a factor running `:group`
    # 1 → 3 → 1 keeps its three levels inside while its ends take level `k`.
    g(c)      = GriddedLayout(:group => Discrete([c]), :x => Discrete([1.0, 2.0]))
    G3        = GriddedLayout(:group => Discrete([1, 2, 3]), :x => Discrete([1.0, 2.0]))
    spread(c) = MarkovStage(g(c), G3; axis=:group, transition_matrix=fill(1 / 3, 3, 1))
    gather(c) = MarkovStage(G3, g(c); axis=:group, transition_matrix=ones(1, 3))
    chain(c)  = spread(c) ∘ gather(c)

    direct = bundle(chain(1).spec, g(7), g(7), chain_interior((g(1), G3, g(1))))
    @test boundaries(direct) == (g(7), G3, g(7))
    round_trip(direct)

    p = chain(1) ⊕ chain(1)
    @test boundaries(components(p)[1]) == (g(1), G3, g(1))
    @test boundaries(components(p)[2]) == (g(2), G3, g(2))
    Λ = fill(1 / 4, 2, 2)
    backward!(p, zeros(2, 2), NamedTuple())
    @test sum(forward!(p, Λ)) ≈ 1.0 atol = 1e-12
end

@testset "chain containing a product over regridding chains — the de Nardi shape" begin
    # Two levels of composite below the chain: the chain states the product's interior, and the
    # product's interior states each factor chain's joins. Nothing in the pass-down reaches those
    # joins, so a contract implemented one level deep cannot rebuild this from the spec.
    factor() = ChainStage((grow(), collapse()))              # `:x` runs 1 → 3 → 1 between size-1 ends
    G        = grow_axis(L_x1, :group, 3)
    ch       = IdentityStage(G) ∘ replicate_across(factor(), :group, 3)

    @test boundaries(ch) == (G, G, G)
    @test interiors(ch) == ((;), ntuple(k -> chain_interior(at_level(k, (L_x1, L, L_x1))), 3))
    nesting_case(ch, ChainStage(ch.spec, boundaries(ch), interiors(ch)); start_l=G, end_l=G)

    # The transition path rebuilds the chain from the spec, so it needs the whole of that
    # construction data. Every leaf here is linear, so its kernel does not move with `V` and the path
    # is the plain iterated sweep.
    V_T, Λ_0 = probe(layout_size(end_layout(ch))), probe(layout_size(start_layout(ch)))
    env_path = [NamedTuple() for _ in 1:3]
    (;V_path, Λ_path) = solve_transition_given_env_path!(ch, env_path; Λ_0, V_T)

    V, Λ = copy(V_T), copy(Λ_0)
    for _ in env_path; V = copy(backward!(ch, V, NamedTuple())); end
    for _ in env_path; Λ = copy(forward!(ch, Λ));                 end
    @test V_path[1]   ≈ V
    @test Λ_path[end] ≈ Λ
    @test sum(Λ_path[end]) ≈ sum(Λ_0)                        # every leaf here conserves mass

    # Leaving the product's interior unstated is under-determined. The factor chain's two ends agree,
    # so the refusal lands on the leaf whose two layouts came out equal rather than at the chain.
    err = @test_throws DimensionMismatch ChainStage(ch.spec, boundaries(ch))
    @test occursin("inside a composite", err.value.msg)
end

# Depth 3, in the extended tier: building this shape spends about 15 minutes in the compiler,
# in type-equality work under `_join`, which is more than the rest of the suite together. The case
# stays here at full size because it is the only one that pins the recursion through a chain
# factor's component interiors; ISSUES.md carries the cost.
EXTENDED && @testset "product over a chain over a product over regridding chains" begin
    # The outer product relevels its chain factor's interior boundaries AND the component
    # interiors under them — the inner product's own per-factor chain joins — onto the outer level.
    S     = GriddedLayout(:group => Discrete([1]), :sector => Discrete([1]),
                          :x => Discrete([1.0, 2.0, 3.0]))
    S_x1  = resize_axis(S, :x, 1)
    inner()  = ChainStage((grow(S_x1, S), collapse(S)))       # `:x` runs 1 → 3 → 1 between size-1 ends
    sector_l = grow_axis(S_x1, :sector, 2)
    factor() = IdentityStage(sector_l) ∘ product(inner(), inner(); axis = :sector) ∘
               IdentityStage(sector_l)

    p = product(factor(), factor(); axis = :group)
    for k in 1:2, chain in components(components(components(p)[k])[2])
        @test all(l -> axis_grid(l, :group) == [k], boundaries(chain))
    end

    Λ = fill(1 / 4, 2, 2, 1)
    backward!(p, zeros(2, 2, 1), NamedTuple())
    @test sum(forward!(p, Λ)) ≈ 1.0 atol = 1e-12
end

@testset "construction errors — one per assert, each naming the fix" begin
    # The single-axis regrid invariant: a primitive may move only its operative axis.
    err = @test_throws ArgumentError MarkovStage(L, L_g2; axis=:x, transition_matrix=fill(1 / 3, 3, 3))
    @test occursin("operative axis", err.value.msg)
    err = @test_throws ArgumentError IdentityStage(L, L_x1)
    @test occursin("no operative axis", err.value.msg)

    # …asserted from the INNER constructor, so assembling the seven fields positionally — the form a
    # relocation rebuilds through — cannot slip a mismatched pair past it.
    s = IdentityStage(L)
    err = @test_throws ArgumentError typeof(s).name.wrapper(s.spec, L, L_x1, s.kernel, s.scratch, s.cache, s.moments)
    @test occursin("no operative axis", err.value.msg)
    # The pair it was built from still goes through, unchanged.
    @test start_layout(typeof(s).name.wrapper(s.spec, L, L, s.kernel, s.scratch, s.cache, s.moments)) == L

    # A literal matrix source of the wrong shape is refused at construction, by the fill that seats
    # it. The shapes are quoted as STORED: `MarkovStage` keeps `K = Tᵀ`, on a `(n_end, n_start)` face.
    err = @test_throws DimensionMismatch MarkovStage(L, L_x1; axis=:x, transition_matrix=ones(3, 3))
    @test occursin("matrix field fill: the source's (3, 3) block does not fit the field's (1, 3) storage", err.value.msg)

    # Chain adjacency, at both entry points.
    err = @test_throws ArgumentError ChainStage((collapse(), IdentityStage(L)))
    @test occursin("successor", err.value.msg)
    @test_throws ArgumentError collapse() ∘ IdentityStage(L)
    err = @test_throws ArgumentError ChainStage((IdentityStage(L) ∘ IdentityStage(L)).spec, (L, L))
    @test occursin("boundary layouts", err.value.msg)

    # Product uniformity: the factors sit between the same two boundaries.
    err = @test_throws ArgumentError product(IdentityStage(L), IdentityStage(L_x1); axis=:group)
    @test occursin("in parallel between the same two boundaries", err.value.msg)

    # The product-level layouts carry the product axis at `n`, refused too small at either end …
    two   = (IdentityStage(L) ⊕ IdentityStage(L)).spec
    L3    = grow_axis(L, :group, 3)
    err   = @test_throws ArgumentError ProductStage(two, L, L)
    @test occursin("one level per component", err.value.msg)
    err = @test_throws ArgumentError ProductStage(two, L2, L)
    @test occursin("`group` axis is size 1", err.value.msg)
    # … and too large, which would otherwise construct and leave the surplus slices at zero.
    @test_throws ArgumentError ProductStage(two, L3, L3)
    err = @test_throws ArgumentError ProductStage(two, L2, L3)
    @test occursin("`group` axis is size 3", err.value.msg)

    # A regridding matrix source handed a single layout: the message names the two-layout form.
    err = @test_throws DimensionMismatch ArgmaxStage(L; axis=:x, reward=zeros(3, 1))
    @test occursin("start_layout, end_layout", err.value.msg)

    # The two-layout form on a chain that regrids, reached directly and through a product component
    # whose interior was left unstated.
    ch = IdentityStage(L) ∘ collapse()
    err = @test_throws ArgumentError bundle(ch.spec, L, L_x1)
    @test occursin("boundary sequence", err.value.msg)
    err = @test_throws ArgumentError ProductStage((ch ⊕ ch).spec, L2, L2_x1)
    @test occursin("boundary sequence", err.value.msg)

    # A stage that does not carry the product axis at all is refused, naming the invariant.
    err = @test_throws ArgumentError IdentityStage(L_g2) ⊕ IdentityStage(L_g2)
    @test occursin("fixed-layout invariant", err.value.msg)
end

@testset "`⊕` splices a product operand on its own axis, and nests one on another" begin
    leg() = IdentityStage(L)
    shape(p) = (length(components(p)), start_layout(p), end_layout(p),
                axis_grid(start_layout(p), :group))
    left, right = (leg() ⊕ leg()) ⊕ leg(), leg() ⊕ (leg() ⊕ leg())
    flat = product(leg(), leg(), leg(); axis = :group)
    @test shape(left) == shape(right) == shape(flat)
    @test round_trip(left) == round_trip(right) == round_trip(flat)

    p, q = leg() ⊕ leg(), leg()
    @test length(components(p ⊕ q)) == 3

    # A product on ANOTHER axis is a factor in its own right, so nesting still builds.
    G  = GriddedLayout(:group => Discrete([1]), :age => Discrete([1]), :x => Discrete([1.0, 2.0]))
    by_age() = replicate_across(IdentityStage(G), :age, 2)
    nested   = by_age() ⊕ by_age()
    @test length(components(nested)) == 2
    @test layout_size(start_layout(nested)) == (2, 2, 2)
end

@testset "`bundle` takes the interior a composite spec needs" begin
    # R12, on the shapes whose two ends do not determine them.
    chain_interior_of(c) = (boundaries = boundaries(c), interiors = interiors(c))

    # A chain whose two ends differ.
    regridding = IdentityStage(L) ∘ collapse()
    b = bundle(regridding.spec, L, L_x1, chain_interior_of(regridding))
    @test boundaries(b) == (L, L, L_x1)
    @test round_trip(b) == round_trip(IdentityStage(L) ∘ collapse())

    # A chain whose ends are equal and whose interior regrids: `:x` runs 1 → 3 → 1.
    inner   = ChainStage((grow(), collapse()))
    squared = bundle(inner.spec, L_x1, L_x1, chain_interior_of(inner))
    @test boundaries(squared) == (L_x1, L, L_x1)
    @test round_trip(squared) == round_trip(ChainStage((grow(), collapse())))

    # The same chain spec as a spec-level factor of a product — what a chain spec could not be while
    # only the two-ends form existed. The interiors are the built chain's, at its own level.
    G     = grow_axis(L_x1, :group, 3)
    pspec = replicate_across(ChainStage((grow(), collapse())).spec, :group, 3)
    p     = bundle(pspec, G, G, ntuple(_ -> chain_interior_of(ChainStage((grow(), collapse()))), 3))
    @test boundaries(components(p)[2]) == map(l -> grow_axis(l, :group, 2:2), (L_x1, L, L_x1))
    @test round_trip(p) == round_trip(replicate_across(ChainStage((grow(), collapse())), :group, 3))

    # Without one, the refusal names the interior form — at the chain when its two ends differ, and
    # at the component that regrids when they do not and the interior does.
    err = @test_throws ArgumentError bundle(regridding.spec, L, L_x1)
    @test occursin("pass the interior it reports", err.value.msg)
    err = @test_throws DimensionMismatch bundle(pspec, G, G)
    @test occursin("the boundaries and interiors that put it between them", err.value.msg)
end

@testset "an under-determined interior built from `FromEnv` sources — square, then refused at fill" begin
    # A literal matrix commits its stage to a fiber shape, so leaving the interior unstated puts two
    # known shapes side by side and construction quotes them both. A `FromEnv` source commits to
    # nothing: the same two constructions come out square all the way down, and the first fill is
    # where the fiber `env` actually holds meets the face the square layouts allocated.
    grow_env()     = MarkovStage(L_x1, L;    axis=:x, transition_matrix=FromEnv(:T))
    collapse_env() = MarkovStage(L,    L_x1; axis=:x, transition_matrix=FromEnv(:S))
    env            = (; T = fill(1 / 3, 3, 1), S = ones(1, 3))

    # The refusal a stage that came out square raises the first time it is swept.
    fill_refusal(stage, l) = @test_throws DimensionMismatch backward!(stage, ones(layout_size(l)), env)

    # `:x` runs 1 → 3 → 1 between size-1 ends, which the stated boundary sequence builds and runs.
    ch = grow_env() ∘ collapse_env()
    @test boundaries(ch) == (L_x1, L, L_x1)
    @test size(backward!(ch, ones(layout_size(L_x1)), env)) == layout_size(L_x1)

    # The two-layout form is legal — the ends agree — and states an interior that does not move.
    square = bundle(ch.spec, L_x1, L_x1)
    @test boundaries(square) == (L_x1, L_x1, L_x1)
    err = fill_refusal(square, L_x1)
    @test occursin("matrix field fill: the source's", err.value.msg)
    @test occursin("the field's (1, 1) storage", err.value.msg)

    # The same through a product whose interior is left unstated — the de Nardi shape, one level
    # deeper, where a literal source raises at the leaf whose two layouts came out equal.
    G   = grow_axis(L_x1, :group, 3)
    ch2 = IdentityStage(G) ∘ replicate_across(ChainStage((grow_env(), collapse_env())), :group, 3)
    @test boundaries(ch2) == (G, G, G)

    square2 = ChainStage(ch2.spec, boundaries(ch2))
    @test boundaries(square2) == (G, G, G)
    factors = square2.buffer.stages[2].buffer.components
    @test all(k -> boundaries(factors[k]) == ntuple(_ -> grow_axis(L_x1, :group, k:k), 3), 1:3)
    fill_refusal(square2, G)
end

end # module
