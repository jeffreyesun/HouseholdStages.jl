# The continuous-θ solver: one scalar choice per origin cell on a banded Gaussian row #
#=====================================================================================#
# Per cell at coordinate `x`, the θ ∈ [θ_lo, θ_hi] maximising `g(θ) = A(x, θ) − cost(θ; env)`, where
# `A = Σ_j w_j·V_end[j]` is the row family's gather over the destination nodes. A rolling frozen scan
# at `nscan` brackets every local maximum, safeguarded Newton/bisection refines each in its bracket,
# and the winning θ* is seated at the buffer eltype with its implicit-function tangent where the
# optimum is interior. Which row the θ names is the family's business
# (`kernels/gaussian_row_kernel.jl`); everything below is common to all of them.

# Nested-Dual probes #
#--------------------#

struct RowProbeInner end
struct RowProbeOuter end
const _ROW_TAG_IN  = typeof(ForwardDiff.Tag(RowProbeInner(), Float64))
const _ROW_TAG_OUT = typeof(ForwardDiff.Tag(RowProbeOuter(), Float64))

"Throwing guard: the buffer eltype must carry at most one lift, the solver's probes owning the other two lanes."
function _assert_single_lift(::Type{T}, stage::String) where {T}
    ForwardDiff.valtype(T) <: ForwardDiff.Dual && error(
        "$stage: a nested (Dual-of-Dual) buffer eltype is unsupported — the solver's θ-probes are " *
        "two-level duals at the model's precision, read positionally, so a second lift would land on a probe lane.")
    return
end

# The solver runs at the model's precision `P = primal_eltype(T)`: probes, tolerances and iterates are
# typed off the `P`-valued `θ` it is handed.

"The Newton stopping tolerance at precision `P`: `1e-12` at `Float64`, `eps(P)^(3/4)` elsewhere (`6.5e-6` at `Float32`)."
_newton_tol(::Type{Float64}) = 1e-12
_newton_tol(::Type{P}) where {P<:AbstractFloat} = eps(P)^(3 // 4)

@inline _refine_accepts(::Type{P}, vθ, vb) where {P} = isfinite(vθ) && vθ >= vb - 4 * eps(P) * abs(vb)

"`(c, c′, c″)` of the cost at `θ` by one nested-Dual evaluation over the FROZEN env. Device-legal."
@inline function _θ_c012(cost, θ::AbstractFloat, envf)
    d = Dual{_ROW_TAG_OUT}(Dual{_ROW_TAG_IN}(θ, one(θ)), Dual{_ROW_TAG_IN}(one(θ), zero(θ)))
    r = cost(d; env=envf)
    return (ForwardDiff.value(ForwardDiff.value(r)),
            ForwardDiff.partials(ForwardDiff.value(r), 1),
            ForwardDiff.partials(ForwardDiff.partials(r, 1), 1))
end

"`(A′, A″)` of the banded objective at `θ` by one nested-Dual gather, V read at its primals. Device-legal."
@inline function _θ_derivs(famf, col, x, θ::AbstractFloat, dest_grid)
    d = Dual{_ROW_TAG_OUT}(Dual{_ROW_TAG_IN}(θ, one(θ)), Dual{_ROW_TAG_IN}(one(θ), zero(θ)))
    r = _row_gather(famf, col, x, d, dest_grid, _frz)
    return (ForwardDiff.partials(ForwardDiff.value(r), 1),
            ForwardDiff.partials(ForwardDiff.partials(r, 1), 1))
end

# Policy tangents — the IFT attach #
#----------------------------------#

"`v` at its primal, with its direction-`k` tangent seeded at precision `P` in the outer probe lane."
@inline _ift_seed(v::Real, k, ::Type{P}) where {P} =
    Dual{_ROW_TAG_OUT}(Dual{_ROW_TAG_IN}(P(_frz(v)), zero(P)),
                       Dual{_ROW_TAG_IN}(P(ForwardDiff.partials(v, k)), zero(P)))

"The frozen `envf` with each floating-point entry re-seeded from `env`'s direction-`k` tangent at precision `P`; `Integer`, `Bool` and non-scalar entries stay frozen."
@inline _ift_env(envf::NamedTuple, env::NamedTuple, k, ::Type{P}) where {P} =
    map((vf, v) -> _ift_entry(vf, v, k, P), envf, env)
@inline _ift_env(envf, env, k, ::Type) = envf

@inline _ift_entry(vf, v::Union{AbstractFloat, ForwardDiff.Dual}, k, ::Type{P}) where {P} = _ift_seed(v, k, P)
@inline _ift_entry(vf, v, k, ::Type) = vf

"Throwing guard, host-side once per `backward!`: no `env` entry may hide a tangent inside a non-scalar value."
function _assert_scalar_env_tangents(env, ::Type{T}, stage::String) where {T}
    hidden(v) = !(v isa Real) && _frz_entry(v) !== v
    (carries_tangents(T) && env isa NamedTuple && any(hidden, values(env))) || return
    error("$stage: env entries $(filter(k -> hidden(env[k]), keys(env))) hide a tangent inside a " *
          "non-scalar value — hoist what the cost reads into a top-level scalar env field.")
end

"the IFT numerator `n_k = ∂ε_k[g_θ]` off one probe of `A − cost`, with `A(θ_d, k)` the family's seeded banded row."
@inline function _ift_numerator(A::F, θf::AbstractFloat, cost, env, envf, k) where {F}
    d = Dual{_ROW_TAG_OUT}(Dual{_ROW_TAG_IN}(θf, one(θf)), Dual{_ROW_TAG_IN}(zero(θf), zero(θf)))
    r = A(d, k) - cost(d; env = _ift_env(envf, env, k, typeof(θf)))
    return ForwardDiff.partials(ForwardDiff.partials(r, 1), 1)
end

"""The seated policy at the primal optimum `θf`: `T(θf)` with exactly zero partials, except at a
strictly interior optimum of a tangent-carrying buffer with finite concave curvature and finite
numerators, where direction `k` takes `−numer(k)/curv()`.
"""
@inline function _ift_seat(::Type{T}, θf, lo, hi, numer::F, curv::G) where {T, F, G}
    (carries_tangents(T) && lo < θf < hi) || return T(θf)
    gθθ = curv()
    (isfinite(gθθ) && gθθ < 0) || return T(θf)
    V = ForwardDiff.valtype(T)
    ṫ = ntuple(k -> V(-numer(k) / gθθ), Val(ForwardDiff.npartials(T)))
    all(isfinite, ṫ) || return T(θf)
    return Dual{ForwardDiff.tagtype(T)}(V(θf), ṫ...)
end

# Per-cell continuous solver #
#----------------------------#

"Backward fiber op: solve every cell of the fiber. The cost and env must be isbits, the closure running on the device."
struct ThetaSolveOp{F, FF, C, E, EF, P<:AbstractFloat}
    fam   :: F           # live (possibly Dual) — envelope value, IFT seeds, degenerate branch
    famf  :: FF          # frozen primals at the model's precision — every scan and derivative
    cost  :: C
    env   :: E
    envf  :: EF
    θ_lo  :: P           # at the model's precision, like every iterate the solver forms from it
    θ_hi  :: P
    nscan :: Int
end

"""Refine one scan bracket `kb` on the FROZEN objective: exact endpoint tests first (the family's
interiority test at `kb = 0`; `F(θ_hi) ≥ 0` at `kb = nscan`, both returning the bound exactly), then
safeguarded Newton/bisection on `F = A′ − c′` in the ε-floored bracket. Never worse than the sampled
`(vb, θ_kb)`. Device-legal.
"""
function _θ_refine(op::ThetaSolveOp{<:Any, <:Any, <:Any, <:Any, <:Any, P}, col, x, dest_grid, kb, vb) where {P}
    (; famf, cost, envf, θ_lo, θ_hi, nscan) = op
    span = θ_hi - θ_lo; Δθ = span / nscan
    ε   = P(1e-8) * span
    tol = _newton_tol(P)
    if kb == 0
        _row_lo_interior(famf, col, x, dest_grid, cost, envf, θ_lo, ε, tol) ||
            return (vb, θ_lo)                               # not interior: exact θ* = θ_lo
    elseif kb == nscan
        d1, _ = _θ_derivs(famf, col, x, θ_hi, dest_grid)
        F = d1 - _θ_c012(cost, θ_hi, envf)[2]
        isfinite(F) && F >= 0 && return (vb, θ_hi)          # still climbing: exact θ* = θ_hi
    end
    lo = max(θ_lo + (kb - 1) * Δθ, θ_lo + ε)
    hi = min(θ_lo + (kb + 1) * Δθ, θ_hi)
    θb = clamp(θ_lo + kb * Δθ, lo, hi)                  # sampled winner, the safeguard anchor
    θ  = kb == 0 ? (lo + hi) / 2 : θb
    a, b = lo, hi
    for _ in 1:25
        d1, d2 = _θ_derivs(famf, col, x, θ, dest_grid)
        _, c1, c2 = _θ_c012(cost, θ, envf)
        F = P(d1 - c1); Fp = P(d2 - c2)                 # the cost closure may answer in another precision
        if !(isfinite(F) && isfinite(Fp))
            θ = (θ + θb) / 2                            # nonfinite: bisect toward the winner
            continue
        end
        F > 0 ? (a = θ) : (b = θ)
        θn = Fp < -tol ? θ - F / Fp : P(NaN)            # Newton iff locally concave…
        !isnan(θn) && abs(θn - θ) <= tol * span && break        # sub-tol Newton step: converged
        (isnan(θn) || θn <= a || θn >= b) && (θn = (a + b) / 2)   # …else bisect the sign bracket
        abs(θn - θ) <= tol * span && (θ = θn; break)
        θ = θn
    end
    vθ = _row_gather(famf, col, x, θ, dest_grid, _frz) - cost(θ; env=envf)
    return _refine_accepts(P, vθ, vb) ? (vθ, θ) : (vb, θ_lo + kb * Δθ)
end

"""Solve one cell's continuous choice: rolling frozen scan over `{θ_lo, …, θ_hi}`, refine EVERY
scan-local maximum, keep the best; a cell the family calls degenerate takes θ* = θ_lo directly.
Returns `(v, θ*)` at the BUFFER eltype `T`, or `(typemin(T), θ_lo)` where every scanned θ is
nonfinite. Device-legal.
"""
function _θ_solve_cell(op::ThetaSolveOp, col, x, dest_grid, ::Type{T}) where {T}
    (; fam, famf, cost, env, envf, θ_lo, θ_hi, nscan) = op
    _row_degenerate(fam, x) &&
        return (_row_gather(fam, col, x, θ_lo, dest_grid) - cost(θ_lo; env), T(θ_lo))

    vf = -Inf; θf = θ_lo
    vL = -Inf
    vC = _row_gather(famf, col, x, θ_lo, dest_grid, _frz) - cost(θ_lo; env=envf)
    isfinite(vC) || (vC = -Inf)
    for k in 0:nscan
        vN = -Inf
        if k < nscan
            θn = θ_lo + (θ_hi - θ_lo) * (k + 1) / nscan
            vN = _row_gather(famf, col, x, θn, dest_grid, _frz) - cost(θn; env=envf)
            isfinite(vN) || (vN = -Inf)
        end
        if vC > -Inf && vC > vL && vC >= vN             # scan-local max, endpoints included
            v, θ = _θ_refine(op, col, x, dest_grid, k, vC)
            v > vf && (vf = v; θf = θ)
        end
        vL = vC; vC = vN
    end
    vf > -Inf || return (typemin(T), T(θ_lo))

    # Envelope value: FULL (possibly Dual) arithmetic — live family and env — at the primal θ*.
    return (_row_gather(fam, col, x, θf, dest_grid) - cost(θf; env),
            _θ_seat(T, op, col, x, dest_grid, θf))
end

"Seat one cell's choice: the primal optimum `θf` with its IFT tangent where interior, the family's own scalars riding the same probe as V and the env."
@inline function _θ_seat(::Type{T}, op::ThetaSolveOp, col, x, dest_grid, θf::P) where {T, P}
    (; fam, famf, cost, env, envf, θ_lo, θ_hi) = op
    A(d, k) = _row_gather(_row_seed(fam, k, P), col, x, d, dest_grid, v -> _ift_seed(v, k, P))
    return _ift_seat(T, θf, θ_lo, θ_hi,
                     k -> _ift_numerator(A, θf, cost, env, envf, k),
                     () -> _θ_derivs(famf, col, x, θf, dest_grid)[2] - _θ_c012(cost, θf, envf)[3])
end

# Per-cell cost scale #
#---------------------#

const _COST_SCALE_KEY = Symbol("#cost_scale")

"A cost shape scaled by the reserved env entry `#cost_scale`; isbits iff the shape is."
struct ScaledCost{C} <: Function
    shape :: C
end
@inline (s::ScaledCost)(θ; env) = env[_COST_SCALE_KEY] * s.shape(θ; env)

@inline _with_scale(env::NamedTuple, κ) = merge(env, NamedTuple{(_COST_SCALE_KEY,)}((κ,)))
@inline _with_scale(::Nothing, κ)       = NamedTuple{(_COST_SCALE_KEY,)}((κ,))

@inline _cell_scale(κ::Real, i) = κ
@inline _cell_scale(κ::AbstractArray, i) = κ[_project(i, length(κ))]

@inline function _at_scale(op::ThetaSolveOp{<:Any, <:Any, <:Any, <:Any, <:Any, P}, κ) where {P}
    return ThetaSolveOp(op.fam, op.famf, op.cost,
                        _with_scale(op.env, κ), _with_scale(op.envf, P(_frz(κ))),
                        op.θ_lo, op.θ_hi, op.nscan)
end

function (op::ThetaSolveOp)(vsf, vfib, θf, κf, origin_grid, dest_grid)
    for i in eachindex(vsf)
        vsf[i], θf[i] = _θ_solve_cell(_at_scale(op, _cell_scale(κf, i)), vfib, origin_grid[i], dest_grid, eltype(θf))
    end
    return vsf
end

_theta_inputs(stage, V_end) =
    (stage.scratch.V_start, V_end, stage.kernel.θstar, stage.scratch.cost_scale.data,
     stage.scratch.kernel_scratch.origin_grid, stage.scratch.kernel_scratch.dest_grid)
granularity(::ThetaSolveOp) = Val(:stratumwise)
