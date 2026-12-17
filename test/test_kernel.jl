using Test
using HouseholdStages
using LinearAlgebra: I

# Phase-2 transition protocol: the duality identity ⟨V_in, Λ_in⟩ = ⟨V_out, Λ_out⟩
# asserted directly on each transition (no stage wrapper). `backward!` = Kᵀ pulls
# values back; `forward!` = K pushes population forward; the bare pairing balances
# whenever the two are an adjoint pair (every transition here except discount).
const HS = HouseholdStages
using .HouseholdStages: axis_position, forward!, backward!,
                        DenseKernel, MatrixField, kernel_scratch, InterpKernel

pairing(a, b) = sum(a .* b)

# Build a `DenseKernel` and its gather scratch from a compact fiber `Kc` (n_out, n_in, dep_sizes…),
# exactly as a stage's `allocate_kernel`/`allocate_scratch` would. Shared with
# `test_transition_flexibility.jl`, which runs in the same module scope.
function dense_kernel(Kc, layout, axis; dep = ())
    n_out, n_in = size(Kc, 1), size(Kc, 2)
    dep_sizes = size(Kc)[3:end]
    array     = Array{eltype(Kc)}(undef, n_out, n_in, dep_sizes...)
    array    .= Kc
    field     = MatrixField(array, axis_position(layout, axis),
                            Tuple(axis_position(layout, a) for a in dep))
    kernel    = DenseKernel(field)
    return (kernel = kernel, scratch = kernel_scratch(kernel, layout, layout, eltype(Kc)))
end

dbwd(dest, d, src) = backward!(dest, d.kernel, src; scratch = d.scratch)
dfwd(dest, d, src) = forward!(dest, d.kernel, src; scratch = d.scratch)

"Assert ⟨backward!(V_out), Λ_in⟩ ≈ ⟨V_out, forward!(Λ_in)⟩ for a dense transition."
function assert_duality(d, V_out, Λ_in, V_in_buf, Λ_out_buf)
    V_in  = dbwd(V_in_buf, d, V_out)
    Λ_out = dfwd(Λ_out_buf, d, Λ_in)
    @test isapprox(pairing(V_in, Λ_in), pairing(V_out, Λ_out); atol = 1e-12)
    return (; V_in, Λ_out)
end

@testset "Identity transition (UniformScaling) — copy both ways, duality holds" begin
    V_out = randn(3, 4); Λ_in = rand(3, 4); Λ_in ./= sum(Λ_in)
    V_in  = backward!(similar(V_out), I, V_out; scratch = (;))
    Λ_out = forward!(similar(Λ_in), I, Λ_in; scratch = (;))
    @test V_in == V_out
    @test Λ_out == Λ_in
    @test isapprox(pairing(V_in, Λ_in), pairing(V_out, Λ_out); atol = 1e-12)
end

@testset "Constant dense matrix-field along one axis — duality holds" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 0.5, 1.0]),
        :z => Discrete([0.5, 1.5]),
    )
    # Stored fiber = K (forward operator): forward! = K·Λ, backward! = Kᵀ·V.
    K  = [0.6 0.25; 0.4 0.75]                      # 2×2 along :z
    d  = dense_kernel(K, layout, :z)

    V_out = randn(3, 2); Λ_in = rand(3, 2); Λ_in ./= sum(Λ_in)
    (; V_in, Λ_out) = assert_duality(d, V_out, Λ_in, similar(V_out), similar(Λ_in))

    # Cross-check the forward action against an explicit Kᵀ contraction over :z.
    @test isapprox(Λ_out, (K * Λ_in')'; atol = 1e-12)
end

@testset "Axis-already-first matrix-field — no-permute fast path" begin
    layout = GriddedLayout(
        :z => Discrete([0.5, 1.5]),
        :wealth => GriddedContinuous([0.0, 1.0, 2.0]),
    )
    K  = [0.9 0.2; 0.1 0.8]
    d  = dense_kernel(K, layout, :z)
    V_out = randn(2, 3); Λ_in = rand(2, 3); Λ_in ./= sum(Λ_in)
    assert_duality(d, V_out, Λ_in, similar(V_out), similar(Λ_in))
    # forward! = K along the first axis.
    @test isapprox(dfwd(similar(Λ_in), d, Λ_in), K * Λ_in; atol = 1e-12)
end

@testset "Axis-varying matrix-field (varies along a dep axis) — duality holds" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0]),   # transitioned axis (3)
        :age => Discrete([1.0, 2.0]),        # dep axis (2)
    )
    # One 3×3 forward matrix per age; each column-stochastic so it's a genuine K.
    Ks = stack([[0.5 0.1 0.0; 0.3 0.6 0.2; 0.2 0.3 0.8],
                [0.7 0.2 0.1; 0.2 0.5 0.3; 0.1 0.3 0.6]])      # (3,3,2)
    d  = dense_kernel(Ks, layout, :wealth; dep = (:age,))

    V_out = randn(3, 2); Λ_in = rand(3, 2); Λ_in ./= sum(Λ_in)
    assert_duality(d, V_out, Λ_in, similar(V_out), similar(Λ_in))

    # Each age slice contracts with its own fiber on forward.
    Λ_out = dfwd(similar(Λ_in), d, Λ_in)
    for a in 1:2
        @test isapprox(Λ_out[:, a], Ks[:, :, a] * Λ_in[:, a]; atol = 1e-12)
    end
end

@testset "Matrix-field varying along two dep axes — batched path, duality holds" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0]),   # transitioned axis (3)
        :age => Discrete([1.0, 2.0]),        # dep axis (2)
        :health => Discrete([1.0, 2.0, 3.0]),   # dep axis (3) ⇒ batch = 6
    )
    # One 3×3 forward matrix per (age, health) cell; each column-stochastic.
    rand_K() = (M = rand(3, 3); M ./ sum(M; dims = 1))
    Ks = stack([rand_K() for _ in 1:6])                         # (3,3,6)
    Ks = reshape(Ks, 3, 3, 2, 3)                                # (n_out,n_in,age,health)
    d  = dense_kernel(Ks, layout, :wealth; dep = (:age, :health))

    V_out = randn(3, 2, 3); Λ_in = rand(3, 2, 3); Λ_in ./= sum(Λ_in)
    assert_duality(d, V_out, Λ_in, similar(V_out), similar(Λ_in))

    # Each (age, health) cell contracts with its own fiber on forward.
    Λ_out = dfwd(similar(Λ_in), d, Λ_in)
    for a in 1:2, h in 1:3
        @test isapprox(Λ_out[:, a, h], Ks[:, :, a, h] * Λ_in[:, a, h]; atol = 1e-12)
    end
end

@testset "Rectangular marginalize (drop an axis) — duality holds" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0]),
        :m => Discrete([1.0, 2.0, 3.0]),   # marginalised (3 → 1)
    )
    K  = ones(1, 3)                                  # forward sums :m; Kᵀ broadcasts
    d  = dense_kernel(K, layout, :m)

    V_out = randn(4, 1); Λ_in = rand(4, 3); Λ_in ./= sum(Λ_in)
    V_in  = dbwd(zeros(4, 3), d, V_out)              # Kᵀ broadcasts V_out across :m
    Λ_out = dfwd(zeros(4, 1), d, Λ_in)               # K sums Λ_in over :m
    @test isapprox(pairing(V_in, Λ_in), pairing(V_out, Λ_out); atol = 1e-12)
    @test all(V_in[:, j] == V_out[:, 1] for j in 1:3)
    @test isapprox(vec(Λ_out), vec(sum(Λ_in; dims = 2)); atol = 1e-12)
end

@testset "PointwiseScale (discount) — asymmetric, not an adjoint pair" begin
    β  = 0.96
    tr = HouseholdStages.PointwiseScale((; data = β), (; data = 1))
    V_out = randn(3, 2); Λ_in = rand(3, 2)
    # forward! = copy (the *undiscounted* population is pushed forward).
    @test forward!(similar(Λ_in), tr, Λ_in; scratch = (;)) == Λ_in
    # backward! = β · V (values are discounted).
    @test isapprox(backward!(similar(V_out), tr, V_out; scratch = (;)), β .* V_out; atol = 1e-14)
end

@testset "Dense kernel op is type-stable (@inferred)" begin
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0]),
        :age => Discrete([1.0, 2.0]),
    )
    Ks = stack([[0.5 0.1 0.0; 0.3 0.6 0.2; 0.2 0.3 0.8],
                [0.7 0.2 0.1; 0.2 0.5 0.3; 0.1 0.3 0.6]])
    d  = dense_kernel(Ks, layout, :wealth; dep = (:age,))
    V_out = randn(3, 2)
    @test (@inferred dbwd(similar(V_out), d, V_out)) isa AbstractArray{Float64, 2}
    @test (@inferred dfwd(similar(V_out), d, V_out)) isa AbstractArray{Float64, 2}
end

# The same kernel over a backing that is no `DenseArray` — a view of the compact array, as
# `bench/stratified/cases.jl` builds it — which is what selects the reference `run_op!` method.
function viewed(d)
    A     = parent(d.kernel)
    field = MatrixField(view(A, axes(A)...), operative_dim(d.kernel), HS.dep_dims(d.kernel.field))
    return (kernel = DenseKernel(field), scratch = d.scratch)
end

# The `run_op!` method an apply of `Op` over `d`'s field selects for payloads shaped like `src`.
which_op(Op, d, src) =
    Base.which(HS.run_op!, Tuple{Op{typeof(d.scratch)}, typeof(src), typeof(src),
                                 typeof(d.kernel.field)})

@testset "Dense apply — reference run_op! method == batched method, axis-middle with deps" begin
    # The reference method (a `mul!` per stratum) must reproduce the batched method bit-for-bit.
    # Exercise an axis-middle, dep-varying case (gather path).
    layout = GriddedLayout(
        :n => Discrete([1.0, 2.0, 3.0]),         # nondep, leading
        :wealth => GriddedContinuous([0.0, 1.0, 2.0]),  # operative (middle)
        :age => Discrete([1.0, 2.0]),            # dep
    )
    Ks = stack([[0.5 0.1 0.0; 0.3 0.6 0.2; 0.2 0.3 0.8],
                [0.7 0.2 0.1; 0.2 0.5 0.3; 0.1 0.3 0.6]])     # (3,3,2)
    d   = dense_kernel(Ks, layout, :wealth; dep = (:age,))
    r   = viewed(d)
    src = randn(3, 3, 2)
    # forward! (K·, DenseApplyOp) and backward! (Kᵀ·, DenseAdjointOp).
    @test dfwd(similar(src), r, src) ≈ dfwd(similar(src), d, src) atol = 1e-12
    @test dbwd(similar(src), r, src) ≈ dbwd(similar(src), d, src) atol = 1e-12
    # The two backings are two different methods, not one path with a branch in it.
    @test which_op(HS.DenseApplyOp, r, src)   != which_op(HS.DenseApplyOp, d, src)
    @test which_op(HS.DenseAdjointOp, r, src) != which_op(HS.DenseAdjointOp, d, src)
end

@testset "Dense apply — reference run_op! method == batched method, single fiber" begin
    # A dep-free field is one fiber, so the batched method multiplies plain matrices rather than a
    # batch. Every fiber shape the dense kernel treats as first-class — square, rectangular, a row
    # (forget) and a column (introduce) — in both geometries: operative axis leading (reshape, no
    # gather) and trailing (gather), and both verbs.
    fibers = ([0.5 0.1 0.4; 0.3 0.6 0.1; 0.2 0.3 0.5],   # 3×3, square
              [0.5 0.1 0.4; 0.3 0.6 0.1],                # 2×3, rectangular
              [0.5 0.1 0.4],                             # 1×3, row: forgets the axis
              reshape([0.5, 0.3, 0.2], 3, 1))            # 3×1, column: introduces it
    for K in fibers, leading in (true, false)
        n_out, n_in = size(K)
        # The layout carries the wider end, so one gather scratch serves both verbs.
        grid   = GriddedContinuous(collect(0.0:(max(n_out, n_in) - 1.0)))
        other  = Discrete([1.0, 2.0])
        layout = leading ? GriddedLayout(:wealth => grid, :n => other) :
                           GriddedLayout(:n => other, :wealth => grid)
        d      = dense_kernel(K, layout, :wealth)
        r      = viewed(d)
        shape(n) = leading ? (n, 2) : (2, n)
        for (apply!, n_src, n_dst) in ((dfwd, n_in, n_out), (dbwd, n_out, n_in))
            src = randn(shape(n_src)...)
            @test apply!(zeros(shape(n_dst)...), r, src) ≈
                  apply!(zeros(shape(n_dst)...), d, src) atol = 1e-12
        end
        @test which_op(HS.DenseApplyOp, r, zeros(shape(n_in)...)) !=
              which_op(HS.DenseApplyOp, d, zeros(shape(n_in)...))
    end

    # A dep axis of *size* 1 is still one fiber, so it takes the same batched method with a 3-D
    # fiber array to flatten rather than the 2-D one a dep-free field supplies.
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]), :age => Discrete([1.0]))
    Ks = reshape([0.5 0.1 0.4; 0.3 0.6 0.1; 0.2 0.3 0.5], 3, 3, 1)
    d  = dense_kernel(Ks, layout, :wealth; dep = (:age,))
    r  = viewed(d)
    for apply! in (dfwd, dbwd)
        src = randn(3, 1)
        @test apply!(zeros(3, 1), r, src) ≈ apply!(zeros(3, 1), d, src) atol = 1e-12
    end
end

@testset "InterpKernel off-grid (right overflow) — exact transpose pair" begin
    # A continuous wealth axis crossed with a discrete :z, so the move acts per z-slice (the
    # real multi-axis use; also dodges the 1-D `eachslice` empty-dims edge). Some destinations
    # overflow past the top node `grid[end]`, exercising the off-grid-RIGHT clamp.
    grid = [0.0, 1.0, 2.0, 3.0]
    layout = GriddedLayout(
        :wealth => GriddedContinuous(grid),
        :z => Discrete([1.0, 2.0]),
    )
    n, nz = length(grid), 2
    # Cols are the two z-slices. Interior landings stay ≤ 3.0; the rest overflow.
    destinations = [0.5 0.5;
                    1.5 2.5;
                    3.5 2.5;    # (3,1) overflows
                    4.0 5.0]    # (4,1), (4,2) overflow
    k       = InterpKernel(destinations, Val(1))
    scratch = HS.kernel_scratch(k, layout, layout, Float64)
    HS.seat_interp!(k, scratch.dest_grid)          # the pair the two verbs then share

    # Materialise K (forward) and B (backward) over the flattened state by pushing basis vectors.
    N  = n * nz
    Kf = zeros(N, N)
    B  = zeros(N, N)
    for j in 1:N
        E = zeros(n, nz); E[j] = 1.0
        Kf[:, j] = vec(forward!(zeros(n, nz), k, E; scratch))
        B[:, j]  = vec(backward!(zeros(n, nz), k, E; scratch))
    end

    # The backward gather is the transpose of the forward split (the K/Kᵀ identity), off-grid
    # included — one seated pair per cell, so both verbs bracket the same two nodes. The weight on
    # that pair is two algebraically-equal expressions of the same operands, so the identity is
    # exact in the bracket and holds to rounding in the weight.
    @test B ≈ transpose(Kf)

    # Forward Young weights are nonnegative and mass-conserving (each source column sums to 1).
    @test all(Kf .>= 0)
    @test all(isapprox.(sum(Kf; dims = 1), 1.0))

    # An overflow cell clamps ALL its mass onto the top node of its own z-slice.
    E = zeros(n, nz); E[3, 1] = 1.0
    Λover = forward!(zeros(n, nz), k, E; scratch)
    @test Λover[:, 1] ≈ [0.0, 0.0, 0.0, 1.0]
    @test sum(Λover) ≈ 1.0

    # Backward value at overflow cells is the CLAMPED top-node value, not a linear extrapolation.
    # With the identity value V(w)=w, the interp returns the destination on interior cells and
    # `grid[end]` on overflow — i.e. exactly `clamp(destination, grid[1], grid[end])`.
    Vout = repeat(grid, 1, nz)
    Vin  = backward!(zeros(n, nz), k, Vout; scratch)
    @test Vin ≈ clamp.(destinations, grid[1], grid[end])
    @test Vin[3, 1] == grid[end]     # clamped to top node, NOT the extrapolated 3.5
    @test Vin[4, 1] == grid[end]     # NOT 4.0
    @test Vin[4, 2] == grid[end]     # NOT 5.0
    @test Vin[3, 1] != destinations[3, 1]

    # Duality holds for arbitrary V, Λ (the off-grid clamp makes the move a genuine transition).
    Vrand = randn(n, nz)
    Λin   = rand(n, nz); Λin ./= sum(Λin)
    Vstart = backward!(zeros(n, nz), k, Vrand; scratch)
    Λout   = forward!(zeros(n, nz), k, Λin; scratch)
    @test isapprox(pairing(Vstart, Λin), pairing(Vrand, Λout); atol = 1e-12)
end
