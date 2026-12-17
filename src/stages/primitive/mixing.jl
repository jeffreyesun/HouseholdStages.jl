# Mixing — a chosen lottery over two transitions, at convex cost in the mixing weight θ.

"""
Mixing choice over a blend `θ ∈ [0,1]` of two column-(sub)stochastic `axis` transitions, `K_A` at
`θ = 1` and `K_B` at `θ = 0`, both [`Source`](@ref)s: per cell, `max_θ θ·y − cost_scale·cost(θ; env)`
on `[0,1]` in the value gain `y = K_AᵀV_end − K_BᵀV_end`. `cost` is a ForwardDiff-differentiable
shape, default `θ²/2`, and `cost_scale` a scalar [`Source`](@ref), default `1.0`, so a quadratic
curvature `c` is `cost_scale = 1/c`; `nscan` is the solver's bracketing resolution.
"""
struct MixingStageSpec{KA, KB, S, Ct} <: AbstractAxisStageSpec
    axis       :: Symbol
    K_A        :: KA
    K_B        :: KB
    nscan      :: Int
    cost_scale :: S
    cost       :: Ct
end

function MixingStageSpec(; axis::Symbol, K_A, K_B, nscan::Int=12, cost_scale=1.0,
                         cost=(θ; env) -> θ^2 / 2)
    return MixingStageSpec(axis, Source{:matrix}(K_A), Source{:matrix}(K_B), nscan,
                           Source{:scalar}(cost_scale), cost)
end

@definestage MixingStage MixingStageSpec

tangent_grade(::MixingStageSpec) = :exact_ae


# Gridded implementation #
#------------------------#

function allocate_kernel(spec::MixingStageSpec, ::Type{T}, start_layout::GriddedLayout,
                         end_layout::GriddedLayout) where {T}
    _assert_single_lift(T, "MixingStage")
    seat(K) = dense_kernel(T, start_layout, end_layout, spec.axis, K)   # a `Source{:matrix}` already
    return MixingKernel(seat(spec.K_A), seat(spec.K_B), zeros(T, layout_size(start_layout)))
end

function allocate_scratch(spec::MixingStageSpec, ::Type{T}, start_layout::GriddedLayout,
                          end_layout::GriddedLayout) where {T}
    merge(io_scratch(start_layout, end_layout, T),
          (cost_scale = ScalarField(spec.cost_scale, start_layout, T),))
end

fields(stage::MixingStage) = (kernel_field(stage.kernel)..., stage.scratch.cost_scale)

"The column-(sub)stochastic guard on both matrices, at construction and after every refill."
function reseat!(stage::MixingStage)
    _mixing_check_stochastic(stage.kernel.kA.field, "K_A")
    _mixing_check_stochastic(stage.kernel.kB.field, "K_B")
    return nothing
end

"The cell solver on `[0, 1]` and the cost, each capturing only its closure and `env`, so the broadcast crosses to a device."
function solve_op(stage::MixingStage, env)
    T = eltype(stage.kernel.θstar)
    _assert_scalar_env_tangents(env, T, "MixingStage")
    P     = primal_eltype(T)
    shape = stage.spec.cost
    slv   = ThetaSolveOp(MixRow(), _row_frz(MixRow(), P), ScaledCost(shape), env, _frz_env(env),
                         zero(P), one(P), stage.spec.nscan)
    return MixSolveOp(MixCellSolve{T, typeof(slv)}(slv), (θ, κ) -> κ * shape(θ; env))
end

struct MixSolveOp{Sl, Ct}
    sol :: Sl
    cst :: Ct
end

inputs(::MixSolveOp, stage::MixingStage, V_end) =
    (stage.scratch.V_start, stage.kernel, V_end, stage.scratch.kernel_scratch, stage.scratch.cost_scale.data)
granularity(::MixSolveOp) = Val(:whole)
function (op::MixSolveOp)(V_start, kernel, V_end, ks, κ)
    a = ks.mixA
    backward!(a, kernel.kA, V_end; scratch = ks.A)                          # a = K_Aᵀ·V_end
    backward!(V_start, kernel.kB, V_end; scratch = ks.B)                    # b = K_Bᵀ·V_end
    @. a = a - V_start                                                      # y = a − b
    @. kernel.θstar = op.sol(V_start, a, κ)                                 # θ* = argmax θ·y − κ·c(θ), at the buffer eltype
    @. V_start = V_start + _frz(kernel.θstar) * a - op.cst(_frz(kernel.θstar), κ)   # V = b + θ*y − κc(θ*), envelope
    return V_start
end

persisted(stage::MixingStage) = (; θstar = stage.kernel.θstar)


# Helpers #
#---------#

# The mixing row family #
#-----------------------#
# The blend is affine in θ, so the θ-solver's row is a scalar pair: `col` the fallback `K_BᵀV`, `x` the gain `y`.

"The mixing row: `θ` weights the cell's gain `x = y` against its fallback value `col = b`."
struct MixRow end

@inline _row_gather(::MixRow, col, x, θ, dest_grid, read::F) where {F} = read(col) + θ * read(x)
@inline _row_frz(fam::MixRow, ::Type) = fam
@inline _row_seed(fam::MixRow, k, ::Type) = fam
@inline _row_degenerate(::MixRow, x) = false

"Whether the frozen objective still climbs at `θ_lo`: the gain beats the cost's own slope there, by a sign test rather than a tolerance on θ."
@inline _row_lo_interior(::MixRow, col, x, dest_grid, cost, envf, θ_lo, ε, tol) =
    x > _θ_c012(cost, θ_lo, envf)[2] + tol

"One cell's weight as a broadcastable function: the θ-solver over [`MixRow`](@ref) at the buffer eltype `T`, the value dropped."
struct MixCellSolve{T, S} <: Function
    slv :: S
end

@inline (f::MixCellSolve{T})(b, y, κ) where {T} =
    _θ_solve_cell(_at_scale(f.slv, κ), b, y, nothing, T)[2]

# The stochastic guard #
#----------------------#

"Refuse a matrix that is not column-substochastic; a field not yet filled (all NaN) is skipped, a device field checked on a host copy."
function _mixing_check_stochastic(field::Field{:matrix}, name::String)
    A = field.data
    reads_env(field.source) && all(x -> isnan(_frz(x)), A) && return
    vals = _frz.(A isa Array ? A : Array(A))
    sums = sum(vals; dims = 1)
    (all(>=(0), vals) && all(<=(1 + 1e-8), sums)) ||
        error("MixingStage: $name is not column-substochastic: minimum entry $(minimum(vals)), worst column sum $(maximum(sums)); every entry must be ≥ 0 and every column must sum to ≤ 1 + 1e-8.")
    return
end
