# GaussianRowKernel — the banded Gaussian row, over a family that names its mean and sd #
#=======================================================================================#
# One stencil for the continuous-θ stages. Per cell at `origin_grid[i]` the row family turns the
# per-cell `θ*` into a Gaussian law on the destination axis, truncated at ±ZMAX·σ and clamped to
# `[g₁, gₙ]`; the row weights `w_j = E[hat_j(t̄)]` (`hat_j` the linear tent at node j) are its exact
# Young split onto the nodes, evaluated by a rolling segment sweep that gather and scatter share.
# `SpreadRow` reads `θ` as the sd of a mean-preserving spread about `x`; `LoadingRow` reads it as a
# loading on an increment, `t = x·(anchor + θ·(μ + σZ))`. A zero sd is the row's deterministic limit.
# The two ends are gridded independently.

using SpecialFunctions: erfc

# Truncation half-width in σ units.
const ZMAX = 8.0

# Every constant is typed off `z`'s primal, so a `Float32` model's rows are `Float32`.
@inline _gs_Φ(z) = erfc(-z / sqrt(oftype(ForwardDiff.value(z), 2))) / 2

@inline _gs_φ(z) = exp(-z^2 / 2) / sqrt(oftype(ForwardDiff.value(z), 2π))

# The row-family protocol #
#-------------------------#
# A family is an isbits value carrying whatever scalars its row needs, defined beside the stage that
# chooses its θ, and it rides both the fiber ops and the kernel across the device seam. Five methods
# make it a family the θ-solver can solve: the row call, two re-typings of its scalars (frozen
# primals for the solver's scan, direction-`k` IFT seeds for the policy tangent), the test for
# whether the objective still climbs at the lower bound of θ, and the test for a cell whose row is
# degenerate at every θ. A family whose θ is seated into a `GaussianRowKernel` defines a sixth, the
# row's transpose, which the forward verb scatters through. `_row_gather`'s `read` selects the
# arithmetic: `identity` for the envelope value, `_frz` for the solver's frozen scan.

function _row_gather end        # (fam, col, x, θ, dest_grid, read) — the banded row
function _row_scatter! end      # (fam, out, mass, x, θ, dest_grid) — its transpose
function _row_frz end           # (fam, ::Type{P}) — scalars → frozen primals at P
function _row_seed end          # (fam, k, ::Type{P}) — scalars → direction-k IFT seeds
function _row_degenerate end    # (fam, x)::Bool — the cell the scan can skip
function _row_lo_interior end   # (fam, col, x, dest_grid, cost, envf, θ_lo, ε, tol)::Bool

@inline _row_gather(fam, col, x, θ, dest_grid) = _row_gather(fam, col, x, θ, dest_grid, identity)

"The per-cell `θstar` along axis `adim` over the row family `fam`, which the stage's `reseat!` seats."
mutable struct GaussianRowKernel{P<:AbstractArray, F}
    θstar :: P
    adim  :: Int
    fam   :: F
end

operative_dim(k::GaussianRowKernel) = k.adim

kernel_scratch(k::GaussianRowKernel, start_layout::GriddedLayout,
               end_layout::GriddedLayout, ::Type{T}) where {T} =
    (origin_grid = collect(primal_eltype(T), axisvalues(start_layout.axes[k.adim])),
     dest_grid   = collect(primal_eltype(T), axisvalues(end_layout.axes[k.adim])))

# Banded row primitives #
#-----------------------#

"The node band `[jlo, jhi]`: nodes with |z| ≤ ZMAX plus one guard node per side, clamped to `[1, n]`."
@inline function _gs_band(dest_grid, x, θ, n)
    zmax = oftype(x, ZMAX)
    jlo = max(searchsortedfirst(dest_grid, x - zmax * θ) - 1, 1)
    jhi = min(searchsortedlast(dest_grid, x + zmax * θ) + 1, n)
    return (jlo, jhi)
end

"The deterministic landing at `t`: a two-node clamped Young split."
@inline function _gs_point_gather(col, t, dest_grid, read::F=identity) where {F}
    n = length(dest_grid)
    n == 1 && return read(col[1])
    tc = clamp(t, dest_grid[1], dest_grid[n])
    j  = min(searchsortedlast(dest_grid, tc), n - 1)
    ω  = (tc - dest_grid[j]) / (dest_grid[j+1] - dest_grid[j])
    a  = read(col[j])
    acc = zero(ω * a)
    ω < 1 && (acc += (1 - ω) * a)
    ω > 0 && (acc += ω * read(col[j+1]))
    return acc
end

@inline function _gs_point_scatter!(out, mass, t, dest_grid)
    n = length(dest_grid)
    n == 1 && (out[1] += mass; return)
    tc = clamp(t, dest_grid[1], dest_grid[n])
    j  = min(searchsortedlast(dest_grid, tc), n - 1)
    ω  = (tc - dest_grid[j]) / (dest_grid[j+1] - dest_grid[j])
    ω < 1 && (out[j]   += (1 - ω) * mass)
    ω > 0 && (out[j+1] += ω * mass)
    return
end

"Banded gather `Σ_j w_j(x, θ)·read(col[j])` from the row centre `x`; `read` is `identity` for the envelope value, `_frz` for the frozen scan."
@inline function _gs_gather_cell(col, x, θ, dest_grid, read::F=identity) where {F}
    acc = zero(θ * read(col[1]))
    θ > 0 || return acc + _gs_point_gather(col, x, dest_grid, read)
    n = length(dest_grid)
    jlo, jhi = _gs_band(dest_grid, x, θ, n)
    jlo == jhi && return acc + read(col[jlo])
    za = (dest_grid[jlo] - x) / θ; Φa = _gs_Φ(za); φa = _gs_φ(za)
    w   = Φa                                            # left tail → band-lo node
    @inbounds for j in jlo:jhi-1
        zb = (dest_grid[j+1] - x) / θ; Φb = _gs_Φ(zb); φb = _gs_φ(zb)
        dΦ = Φb - Φa; dφ = φb - φa; Δ = dest_grid[j+1] - dest_grid[j]
        w += max(((dest_grid[j+1] - x) * dΦ + θ * dφ) / Δ, zero(Δ))   # falling piece → node j
        w > 0 && (acc += w * read(col[j]))
        w  = max(((x - dest_grid[j]) * dΦ - θ * dφ) / Δ, zero(Δ))     # rising piece → node j+1
        za = zb; Φa = Φb; φa = φb
    end
    w += 1 - Φa                                         # right tail → band-hi node
    w > 0 && (acc += w * read(col[jhi]))
    return acc
end

"The transpose of [`_gs_gather_cell`](@ref): `out[j] += w_j·mass`."
@inline function _gs_scatter_cell!(out, mass, x, θ, dest_grid)
    if θ > 0
        n = length(dest_grid)
        jlo, jhi = _gs_band(dest_grid, x, θ, n)
        if jlo == jhi
            @inbounds out[jlo] += mass
            return
        end
        za = (dest_grid[jlo] - x) / θ; Φa = _gs_Φ(za); φa = _gs_φ(za)
        w  = Φa                                         # left tail → band-lo node
        @inbounds for j in jlo:jhi-1
            zb = (dest_grid[j+1] - x) / θ; Φb = _gs_Φ(zb); φb = _gs_φ(zb)
            dΦ = Φb - Φa; dφ = φb - φa; Δ = dest_grid[j+1] - dest_grid[j]
            w += max(((dest_grid[j+1] - x) * dΦ + θ * dφ) / Δ, zero(Δ))   # falling piece → node j
            w > 0 && (out[j] += w * mass)
            w  = max(((x - dest_grid[j]) * dΦ - θ * dφ) / Δ, zero(Δ))     # rising piece → node j+1
            za = zb; Φa = Φb; φa = φb
        end
        w += 1 - Φa                                     # right tail → band-hi node
        w > 0 && (out[jhi] += w * mass)
    else
        _gs_point_scatter!(out, mass, x, dest_grid)
    end
    return
end

# Kernel verbs #
#--------------#

struct GaussianRowGatherOp{F}
    fam :: F
end
function (op::GaussianRowGatherOp)(vout, vin, θcol, origin_grid, dest_grid)
    for i in eachindex(vout)
        vout[i] = _row_gather(op.fam, vin, origin_grid[i], θcol[i], dest_grid)
    end
    return vout
end

struct GaussianRowScatterOp{F}
    fam :: F
end
function (op::GaussianRowScatterOp)(λout, λin, θcol, origin_grid, dest_grid)
    fill!(λout, zero(eltype(λout)))
    for i in eachindex(λin)
        mass = λin[i]
        iszero(mass) || _row_scatter!(op.fam, λout, mass, origin_grid[i], θcol[i], dest_grid)
    end
    return λout
end

backward!(V_start, k::GaussianRowKernel, V_end; scratch) =
    stratified!(GaussianRowGatherOp(k.fam), V_start, V_end, k.θstar,
                scratch.origin_grid, scratch.dest_grid; dims=k.adim)
forward!(Λ_end, k::GaussianRowKernel, Λ_start; scratch) =
    stratified!(GaussianRowScatterOp(k.fam), Λ_end, Λ_start, k.θstar,
                scratch.origin_grid, scratch.dest_grid; dims=k.adim)
