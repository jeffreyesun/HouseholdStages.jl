# `ContinuousArgmaxStage`: a monotone divide-and-conquer walk over the destination nodes, a parabolic
# vertex for the off-grid policy, then a reseating of the bins the argmax jumps across as lotteries.

"""
Continuous argmax over one named continuous `axis`: per origin cell `x`, the FLOAT destination
`a' ∈ [grid_1, grid_n]` maximising the pairwise reward plus `interp(V_end, a')`. The payoff declares
the `axis` coordinate at origin and destination as `before` and `after` beside its dep axes —
`(; before, after[, dep…][, env])` — and must be supermodular unless `skip_monotonicity_check`, or
is scanned at every node where it is not under `scan_unless_supermodular`; it carries no discount.
`refinement` places the policy off the grid: `ParabolicVertex()`, the default, at the vertex of the
parabola through the walk's best node and its neighbours; `ConsumptionSavingsStage` passes its
endogenous-grid solve.
"""
struct ContinuousArgmaxStageSpec{R, F} <: AbstractAxisStageSpec
    reward                   :: R
    axis                     :: Symbol
    skip_monotonicity_check  :: Bool
    scan_unless_supermodular :: Bool
    refinement               :: F
end

struct ParabolicVertex end

ContinuousArgmaxStageSpec(; reward, axis::Symbol, skip_monotonicity_check::Bool = false,
                           scan_unless_supermodular::Bool = false, refinement = ParabolicVertex()) =
    ContinuousArgmaxStageSpec(Source{:matrix}(reward), axis, skip_monotonicity_check,
                              scan_unless_supermodular, refinement)

@definestage ContinuousArgmaxStage ContinuousArgmaxStageSpec

tangent_grade(::ContinuousArgmaxStageSpec) = :exact_ae


# Gridded implementation #
#------------------------#

allocate_kernel(spec::ContinuousArgmaxStageSpec, ::Type{T}, start_layout::GriddedLayout, ::GriddedLayout) where {T} =
    InterpKernel(zeros(T, layout_size(start_layout)), Val(axis_position(start_layout, spec.axis)))

function allocate_scratch(spec::ContinuousArgmaxStageSpec, ::Type{T}, start_layout::GriddedLayout,
                          end_layout::GriddedLayout) where {T}
    U = matrix_field(T, start_layout, end_layout, spec.axis, spec.reward)
    return merge(io_scratch(start_layout, end_layout, T),
                 (U = U, bestk = Array{Int}(undef, layout_size(start_layout)), monotone = Ref(true)))
end

allocate_cache(spec::ContinuousArgmaxStageSpec, ::Type{T}, start_layout::GriddedLayout,
               end_layout::GriddedLayout) where {T} =
    (end_grid   = collect(primal_eltype(T), axis_grid(end_layout, spec.axis)),
     start_grid = collect(primal_eltype(T), axis_grid(start_layout, spec.axis)))

fields(stage::ContinuousArgmaxStage) = (stage.scratch.U,)

"The supermodularity guard: a failing face is refused, or under `scan_unless_supermodular` walked by the brute scan."
function reseat!(stage::ContinuousArgmaxStage)
    (; spec, scratch) = stage
    spec.skip_monotonicity_check && return
    scratch.monotone[] = spec.scan_unless_supermodular ? _caC_supermodular(scratch.U) : _caC_check_supermodular(scratch.U)
    return
end

solve_op(stage::ContinuousArgmaxStage, env) =
    CaCSolveOp(stage.spec.refinement, stage.scratch.monotone[] ? _ca_divide_conquer_walk! : _brute_walk!)

"Per stratum: the node walk into `bestk`, the vertex at every origin, then a lottery at each bin the argmax switches inside."
struct CaCSolveOp{R, W}
    refinement :: R
    walk!      :: W
end
function (op::CaCSolveOp)(vsfib, lo, hi, pfib, vfib, face, dest_grid, origin_grid, bestk)
    op.walk!(vsfib, bestk, vfib, face)
    for i in eachindex(vsfib)
        pfib[i] = _caC_refine_vertex(face, vfib, dest_grid, bestk[i], i)
    end
    SeatInterpOp()(lo, hi, pfib, dest_grid)
    for i in 1:(length(vsfib) - 1)                 # ascending: a doubly-claimed bin keeps the right-hand switch
        _caC_seat_switch!(lo, hi, pfib, face, vfib, dest_grid, origin_grid, bestk, i)
    end
    return vsfib
end

inputs(::CaCSolveOp, stage::ContinuousArgmaxStage, V_end) =
    (stage.scratch.V_start, stage.kernel.lo, stage.kernel.hi, destinations(stage.kernel), V_end,
     stage.scratch.U, stage.cache.end_grid, stage.cache.start_grid, stage.scratch.bestk)
granularity(::CaCSolveOp) = Val(:stratumwise)

persisted(stage::ContinuousArgmaxStage) = (; destinations = destinations(stage.kernel))


# Helpers #
#---------#

# The supermodularity guard #
#---------------------------#

"The relative slack of a comparison of differenced values at eltype `T`: `1e-9`, floored at a few ulps, which binds only below `Float64`."
@inline function _guard_slack(::Type{T}) where {T}
    P = float(primal_eltype(T))
    return max(P(1e-9), 8 * eps(P))
end

# Whether the reward face `[after, before, dep…]` has increasing differences, one pass per dep combination.
function _has_increasing_differences(U::MatrixField)
    A = U.data
    @inbounds for dc in CartesianIndices(Base.tail(Base.tail(size(A))))
        face = view(A, :, :, dc.I...)
        for w in 1:size(A, 2)-1, a in 1:size(A, 1)-1
            u00 = face[a, w];   u10 = face[a+1, w]
            u01 = face[a, w+1]; u11 = face[a+1, w+1]
            (isfinite(u00) & isfinite(u10) & isfinite(u01) & isfinite(u11)) || continue
            tol = _guard_slack(eltype(A)) * (1 + max(abs(u00), abs(u10), abs(u01), abs(u11)))
            (u11 - u01) < (u10 - u00) - tol && return false
        end
    end
    return true
end

"Whether the reward face is supermodular; a device-resident face is checked on a host copy."
function _caC_supermodular(U::MatrixField)
    Uh = U.data isa Array ? U : MatrixField(Array(U.data), operative_dim(U), dep_dims(U))
    all(isnan, Uh.data) && return true            # a face not yet filled — NaN until its first refill — has nothing to check
    return _has_increasing_differences(Uh)
end

_caC_check_supermodular(U::MatrixField) = _caC_supermodular(U) || error(
    "ContinuousArgmaxStage: the monotone node walk needs a supermodular reward (increasing " *
    "differences violated). Pass `skip_monotonicity_check = true` to skip this check.")

# Per-column continuous solver #
#------------------------------#

"""The off-grid policy at origin `i` given the walk's best node `k`: the vertex of the parabola through
the three node objective values around `k`, clamped to `[g[k-1], g[k+1]]`, or `k` itself at a grid
edge, a non-finite neighbour or a non-concave fit.
"""
@inline function _caC_refine_vertex(face, vfib, dest_grid, k, i)
    f0    = face[k, i] + vfib[k]
    astar = oftype(f0, dest_grid[k])
    if !(k == 1 || k == length(dest_grid))
        fm1 = face[k - 1, i] + vfib[k - 1]
        fp1 = face[k + 1, i] + vfib[k + 1]
        if isfinite(_frz(fm1)) && isfinite(_frz(fp1))
            dm1   = f0 - fm1; dp1 = f0 - fp1
            dl    = dest_grid[k] - dest_grid[k - 1]; dr = dest_grid[k + 1] - dest_grid[k]
            denom = dm1 * dr + dp1 * dl
            # Concavity, decided at the primal.
            _frz(denom) > 1e-14 &&
                (astar = clamp(dest_grid[k] + (dm1 * dr^2 - dp1 * dl^2) / (2 * denom),
                               dest_grid[k - 1], dest_grid[k + 1]))
        end
    end
    return astar
end

@inline _ca_infeasible(v) = _frz(v) == -Inf

"Scan choices `lb:ub` at origin `i`, writing the best node and its value; comparison at the primal, storage in live arithmetic. Device-legal."
@inline function _ca_scan_choices!(Vs_col, pol_col, Vc_col, u_slice, i, lb::Int, ub::Int)
    @inbounds begin
        best = typemin(eltype(Vs_col)); best_p = _frz(best); ba = lb
        for a in lb:ub
            v  = u_slice[a, i] + Vc_col[a]
            vp = _frz(v)
            vp > best_p && (best_p = vp; best = v; ba = a)
        end
        pol_col[i] = ba; Vs_col[i] = best
    end
    return
end

"""The monotone node walk, `O(n_origin log n_origin)`: solve `i = n_origin` by a full scan and `i = 1`
inside its bracket, then sweep halving segment lengths, each midpoint scanning between anchors
already solved. Origins (`Vs_col`) and choices (`Vc_col`) need not be equinumerous. Device-legal.
"""
function _ca_divide_conquer_walk!(Vs_col, pol_col, Vc_col, u_slice)
    n_choice = length(Vc_col); n_origin = length(Vs_col)
    @inbounds begin
        _ca_scan_choices!(Vs_col, pol_col, Vc_col, u_slice, n_origin, 1, n_choice)
        n_origin <= 1 && return
        ub1 = _ca_infeasible(Vs_col[n_origin]) ? n_choice : pol_col[n_origin]
        _ca_scan_choices!(Vs_col, pol_col, Vc_col, u_slice, 1, 1, ub1)
        seg = prevpow(2, n_origin - 1)
        while seg >= 1
            i = 1 + seg
            while i < n_origin
                lb = _ca_infeasible(Vs_col[i - seg]) ? 1 : pol_col[i - seg]
                j  = min(i + seg, n_origin)
                ub = _ca_infeasible(Vs_col[j]) ? n_choice : pol_col[j]
                _ca_scan_choices!(Vs_col, pol_col, Vc_col, u_slice, i, lb, ub)
                i += 2 * seg
            end
            seg >>= 1
        end
    end
    return
end

"Whether the objective at origin `i` dips strictly below its value at `k2` somewhere between nodes `k1` and `k2`."
@inline function _caC_has_valley(face, vfib, k1, k2, i)
    f2 = _frz(face[k2, i] + vfib[k2])
    tol = _guard_slack(typeof(f2)) * (1 + abs(f2))
    for a in (k1 + 1):(k2 - 1)
        _frz(face[a, i] + vfib[a]) < f2 - tol && return true
    end
    return false
end

"The origin bin holding `x̄` and that bin's edges; bins are the intervals between grid midpoints, truncated at the grid's ends."
@inline function _caC_bin(g, x̄, i)
    n = length(g)
    c = _frz(x̄) <= (g[i] + g[i+1]) / 2 ? i : i + 1
    return (c, c == 1 ? g[1] : (g[c-1] + g[c]) / 2, c == n ? g[n] : (g[c] + g[c+1]) / 2)
end

"""Reseat as a two-mode lottery the bin holding a switch of the argmax between origins `i` and `i+1`,
returning the bin it claimed or `0`. The crossing `x̄` is one secant step on the mode value gap, and
the bin's mass divides by the fraction either side of it.
"""
@inline function _caC_seat_switch!(lo, hi, x, face, vfib, dest_grid, origin_grid, bestk, i)
    k1 = bestk[i]; k2 = bestk[i + 1]
    k2 > k1 + 1 || return 0
    _caC_has_valley(face, vfib, k1, k2, i) || return 0
    Φ0 = (face[k2, i]     + vfib[k2]) - (face[k1, i]     + vfib[k1])
    Φ1 = (face[k2, i + 1] + vfib[k2]) - (face[k1, i + 1] + vfib[k1])
    (_frz(Φ0) < 0) & (0 < _frz(Φ1) < Inf) || return 0
    x̄ = origin_grid[i] + (origin_grid[i+1] - origin_grid[i]) * (Φ0 / (Φ0 - Φ1))
    c, l, r = _caC_bin(origin_grid, x̄, i)
    w = (x̄ - l) / (r - l)
    lo[c] = k1; hi[c] = k2
    x[c]  = w * dest_grid[k1] + (1 - w) * dest_grid[k2]
    return c
end
