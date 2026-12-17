# Per origin cell `x`, the spread sd θ ∈ [0, θ_max] maximising `A(x, θ) − cost_scale·cost(θ; env)`,
# `A = Σ_j w_j(x, θ)·V_end[j]` the Gaussian-Young row of `GaussianRowKernel`'s spread family.

"""
Continuous mean-preserving-spread choice over `axis`: per cell, the spread sd `θ ∈ [0, θ_max]` of a
clamped Gaussian-Young spread of the next state at cost `cost_scale·cost(θ; env)`, θ*(x) seated into
a [`GaussianRowKernel`](@ref). `cost` is a ForwardDiff-differentiable shape (default zero),
`cost_scale` a scalar [`Source`](@ref) (default `1.0`), `nscan` the solver's bracketing resolution.
"""
struct MeanPreservingSpreadStageSpec{S, C} <: AbstractAxisStageSpec
    axis       :: Symbol
    θ_max      :: Float64
    nscan      :: Int
    cost_scale :: S
    cost       :: C
end

function MeanPreservingSpreadStageSpec(; axis::Symbol, θ_max, nscan::Int=12, cost_scale=1.0,
                                       cost=(θ; env) -> zero(θ))
    θ_max > 0 && isfinite(θ_max) || throw(ArgumentError("MeanPreservingSpreadStage: `θ_max` must be positive and finite; got $θ_max."))
    return MeanPreservingSpreadStageSpec(axis, Float64(θ_max), nscan,
                                         Source{:scalar}(cost_scale), cost)
end

@definestage MeanPreservingSpreadStage MeanPreservingSpreadStageSpec

tangent_grade(::MeanPreservingSpreadStageSpec) = :exact_ae


# Gridded implementation #
#------------------------#

function allocate_kernel(spec::MeanPreservingSpreadStageSpec, ::Type{T}, start_layout::GriddedLayout,
                         ::GriddedLayout) where {T}
    _assert_single_lift(T, "MeanPreservingSpreadStage")
    return GaussianRowKernel(zeros(T, layout_size(start_layout)),
                             axis_position(start_layout, spec.axis), SpreadRow())
end

function allocate_scratch(spec::MeanPreservingSpreadStageSpec, ::Type{T}, start_layout::GriddedLayout,
                          end_layout::GriddedLayout) where {T}
    merge(io_scratch(start_layout, end_layout, T),
          (cost_scale = ScalarField(spec.cost_scale, start_layout, T),))
end

fields(stage::MeanPreservingSpreadStage) = (stage.scratch.cost_scale,)

"The frozen env serves the solver, the live one the envelope value."
function solve_op(stage::MeanPreservingSpreadStage, env)
    _assert_scalar_env_tangents(env, eltype(stage.kernel.θstar), "MeanPreservingSpreadStage")
    P   = primal_eltype(eltype(stage.kernel.θstar))
    fam = stage.kernel.fam
    return ThetaSolveOp(fam, _row_frz(fam, P), ScaledCost(stage.spec.cost), env, _frz_env(env),
                        zero(P), P(stage.spec.θ_max), stage.spec.nscan)
end

inputs(::ThetaSolveOp, stage::MeanPreservingSpreadStage, V_end) = _theta_inputs(stage, V_end)

persisted(stage::MeanPreservingSpreadStage) = (; θstar = stage.kernel.θstar)


# Helpers #
#---------#

"The mean-preserving-spread row: `θ` is the Gaussian sd itself, about the cell's own coordinate, and the family carries no scalars."
struct SpreadRow end

@inline _row_gather(::SpreadRow, col, x, θ, dest_grid, read::F) where {F} =
    _gs_gather_cell(col, x, θ, dest_grid, read)
@inline _row_scatter!(::SpreadRow, out, mass, x, θ, dest_grid) =
    _gs_scatter_cell!(out, mass, x, θ, dest_grid)
@inline _row_frz(fam::SpreadRow, ::Type) = fam
@inline _row_seed(fam::SpreadRow, k, ::Type) = fam
@inline _row_degenerate(::SpreadRow, x) = false

@inline _mps_slope(col, dest_grid, j) =
    (_frz(col[j+1]) - _frz(col[j])) / (dest_grid[j+1] - dest_grid[j])

"""The interpolant's one-sided slopes at `x`, which price the kink `A′(0⁺) = φ(0)·(s_R − s_L)`: the
bracketing interval's off a node, zero outward at an end node and both zero outside the grid.
"""
@inline function _mps_kink_slopes(col, x, dest_grid)
    n = length(dest_grid)
    z = zero(x)
    n == 1 && return (z, z)
    (x < dest_grid[1] || x > dest_grid[n]) && return (z, z)       # clamped: all mass at one end node
    x == dest_grid[1] && return (z, _mps_slope(col, dest_grid, 1))
    x == dest_grid[n] && return (_mps_slope(col, dest_grid, n - 1), z)
    j = searchsortedlast(dest_grid, x)
    x == dest_grid[j] || return (_mps_slope(col, dest_grid, j), _mps_slope(col, dest_grid, j))
    return (_mps_slope(col, dest_grid, j - 1), _mps_slope(col, dest_grid, j))
end

"Whether the frozen objective still climbs at `θ_lo = 0`, by the analytic kink price `A′(0⁺) = φ(0)·(s_R − s_L)` against an fp noise floor and the cost's own slope."
@inline function _row_lo_interior(::SpreadRow, col, x, dest_grid, cost, envf, θ_lo, ε, tol)
    sL, sR = _mps_kink_slopes(col, x, dest_grid)
    a0    = _gs_φ(θ_lo) * (sR - sL)
    atol0 = tol * _gs_φ(θ_lo) * (abs(sL) + abs(sR))
    c1    = _θ_c012(cost, θ_lo, envf)[2]
    return isfinite(a0) && a0 > c1 + atol0
end
