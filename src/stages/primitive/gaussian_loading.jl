# Gaussian loading with a CONTINUOUS choice: per cell at axis coordinate `x`, the loading
# θ ∈ [θ_lo, θ_hi] maximising `g(θ) = A(x, θ) − cost(θ; env)`, where `A = Σ_j w_j(m, s)·V_end[j]` sums
# the truncated-Gaussian Young row of `GaussianRowKernel`'s loading family at mean `m = x·(anchor + θμ)` and sd
# `s = |x|·θ·σ`, so the next coordinate is `x·(anchor + θ·(μ + σZ))`.

"""
Continuous Gaussian-loading choice over `axis`: per cell at coordinate `x`, pick the loading
`θ ∈ [θ_lo, θ_hi]` (`loading_bounds`, default `(0, 1)`) on a truncated-Gaussian increment — next
coordinate `x·(anchor + θ·(μ + σZ))` — at cost `cost_scale·cost(θ; env)`, seating the per-cell
winner θ*(x) into a [`GaussianRowKernel`](@ref). `cost` is the ForwardDiff-differentiable cost
shape (default zero) and `cost_scale` a scalar [`Source`](@ref) scaling it,
default `1.0`. `anchor`, `increment_mean` and `increment_sd` are scalar sources; `nscan` is the
solver's bracketing resolution.
"""
struct GaussianLoadingStageSpec{A, Mu, Sd, Sc, C} <: AbstractAxisStageSpec
    axis           :: Symbol
    anchor         :: A
    increment_mean :: Mu
    increment_sd   :: Sd
    θ_lo           :: Float64
    θ_hi           :: Float64
    nscan          :: Int
    cost_scale     :: Sc
    cost           :: C
end

function GaussianLoadingStageSpec(; axis::Symbol=:wealth, anchor, increment_mean, increment_sd,
                                  loading_bounds=(0.0, 1.0), nscan::Int=12, cost_scale=1.0,
                                  cost=(θ; env) -> zero(θ))
    #TODO Signed loadings: needs `|x·θ|·σ` at both row sites plus the |θ| kink at 0.
    lo, hi = Float64(loading_bounds[1]), Float64(loading_bounds[2])
    0 <= lo < hi && isfinite(hi) || throw(ArgumentError("GaussianLoadingStage: `loading_bounds` must be `0 ≤ lo < hi < Inf`; got $loading_bounds."))
    !(increment_sd isa Real) || increment_sd > 0 || throw(ArgumentError("GaussianLoadingStage: `increment_sd` must be positive; got $increment_sd."))
    return GaussianLoadingStageSpec(axis, anchor, increment_mean, increment_sd, lo, hi, nscan,
                                    Source{:scalar}(cost_scale), cost)
end

@definestage GaussianLoadingStage GaussianLoadingStageSpec

tangent_grade(::GaussianLoadingStageSpec) = :exact_ae


# Gridded implementation #
#------------------------#

function allocate_kernel(spec::GaussianLoadingStageSpec, ::Type{T}, start_layout::GriddedLayout,
                         ::GriddedLayout) where {T}
    _assert_single_lift(T, "GaussianLoadingStage")
    prim(v) = v isa Real ? T(v) : T(NaN)
    return GaussianRowKernel(zeros(T, layout_size(start_layout)),
                             axis_position(start_layout, spec.axis),
                             LoadingRow(prim(spec.anchor), prim(spec.increment_mean),
                                        prim(spec.increment_sd)))
end

function allocate_scratch(spec::GaussianLoadingStageSpec, ::Type{T}, start_layout::GriddedLayout,
                          end_layout::GriddedLayout) where {T}
    merge(io_scratch(start_layout, end_layout, T),
          (anchor     = ScalarField(spec.anchor,         start_layout, T),
           inc_mean   = ScalarField(spec.increment_mean, start_layout, T),
           inc_sd     = ScalarField(spec.increment_sd,   start_layout, T),
           cost_scale = ScalarField(spec.cost_scale,     start_layout, T)))
end

fields(stage::GaussianLoadingStage) =
    (stage.scratch.anchor, stage.scratch.inc_mean, stage.scratch.inc_sd, stage.scratch.cost_scale)

function reseat!(stage::GaussianLoadingStage)
    stage.kernel.fam = LoadingRow(stage.scratch.anchor.data, stage.scratch.inc_mean.data,
                                  stage.scratch.inc_sd.data)
    return nothing
end

"The frozen family and env serve the solver, the live ones the envelope value."
function solve_op(stage::GaussianLoadingStage, env)
    kernel = stage.kernel
    _assert_scalar_env_tangents(env, eltype(kernel.θstar), "GaussianLoadingStage")
    P    = primal_eltype(eltype(kernel.θstar))
    famf = _row_frz(kernel.fam, P)
    @assert famf.σ > 0
    return ThetaSolveOp(kernel.fam, famf, ScaledCost(stage.spec.cost), env, _frz_env(env),
                        P(stage.spec.θ_lo), P(stage.spec.θ_hi), stage.spec.nscan)
end

inputs(::ThetaSolveOp, stage::GaussianLoadingStage, V_end) = _theta_inputs(stage, V_end)

persisted(stage::GaussianLoadingStage) = (; θstar = stage.kernel.θstar)


# Helpers #
#---------#

# The loading row family #
#------------------------#

"The loading row: `θ` scales the increment, so the cell at `x` draws a Gaussian of mean `x·(anchor + θμ)` and sd `|x|·θ·σ`; a zero sd takes the deterministic landing."
struct LoadingRow{S<:Real}
    anchor :: S
    μ      :: S
    σ      :: S
end

@inline function _row_gather(fam::LoadingRow, col, x, θ, dest_grid, read::F) where {F}
    m = x * (fam.anchor + θ * fam.μ)
    s = abs(x) * θ * fam.σ
    return s > 0 ? _gs_gather_cell(col, m, s, dest_grid, read) :
                   _gs_point_gather(col, m, dest_grid, read)
end

@inline function _row_scatter!(fam::LoadingRow, out, mass, x, θ, dest_grid)
    m = x * (fam.anchor + θ * fam.μ)
    s = abs(x) * θ * fam.σ
    s > 0 ? _gs_scatter_cell!(out, mass, m, s, dest_grid) :
            _gs_point_scatter!(out, mass, m, dest_grid)
    return
end

@inline _row_frz(fam::LoadingRow, ::Type{P}) where {P} =
    LoadingRow(P(_frz(fam.anchor)), P(_frz(fam.μ)), P(_frz(fam.σ)))
@inline _row_seed(fam::LoadingRow, k, ::Type{P}) where {P} =
    LoadingRow(_ift_seed(fam.anchor, k, P), _ift_seed(fam.μ, k, P), _ift_seed(fam.σ, k, P))

#TODO The x == 0 shortcut assumes the cost is minimized at θ_lo (true of every shipping
# cost); a cost with an interior minimum would need a scan over cost alone.
@inline _row_degenerate(::LoadingRow, x) = iszero(x)

"Whether the frozen objective still climbs at `θ_lo`, by an ε-probe of `F = A′ − c′` just inside the bound — the row needs a strictly positive sd to be differentiable."
@inline function _row_lo_interior(fam::LoadingRow, col, x, dest_grid, cost, envf, θ_lo, ε, tol)
    d1, _ = _θ_derivs(fam, col, x, θ_lo + ε, dest_grid)
    F = d1 - _θ_c012(cost, θ_lo, envf)[2]
    return !(isfinite(F) && F <= 0)
end
