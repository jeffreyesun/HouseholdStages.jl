# lift_jacobian (forward-mode + adjoints) #
#=========================================#

# Primal reads #
#--------------#

"The plain value at the bottom of a nested `Dual`; the identity on any other `Real`."
@inline _frz(x::ForwardDiff.Dual) = _frz(ForwardDiff.value(x))
@inline _frz(x::Real)             = x

_frz_env(env::NamedTuple) = map(_frz_entry, env)
_frz_env(env) = env

@inline _frz_entry(v::Real) = _frz(v)
@inline _frz_entry(v)       = v isa AbstractArray{<:ForwardDiff.Dual} ? _frz.(v) : _frz_env(v)

carries_tangents(::Type)                      = false
carries_tangents(::Type{<:ForwardDiff.Dual})  = true

"The primal float type under any ForwardDiff tangent lanes; grids collect at it, tangent-free, so they never collide with the θ-solvers' probe tags."
primal_eltype(::Type{T}) where {T} = T
primal_eltype(::Type{T}) where {T<:ForwardDiff.Dual} = primal_eltype(ForwardDiff.valtype(T))

# Lifts #
#-------#

"Rebundle a stage's spec against its own layouts at buffer eltype `T`: a lift, which keeps the precision (`primal_eltype(T)` must equal the layouts'); `with_precision` changes it."
with_eltype(stage::AbstractStage, ::Type{T}) where {T} =
    (_assert_lift_precision(stage, T); _rebuild(stage, stage.spec, T))

_assert_lift_precision(stage, ::Type{T}) where {T} =
    primal_eltype(T) === eltype(start_layout(stage)) || throw(ArgumentError("with_eltype: a lift keeps the precision; $T has primal $(primal_eltype(T)) and the layouts declare $(eltype(start_layout(stage)))."))

"Rebuild `stage` at precision `F`: every layout retyped, every leaf rebuilt from its spec."
with_precision(stage::AbstractStage, ::Type{F}) where {F<:AbstractFloat} =
    _rebuild(stage, stage.spec, F)

_retype(l::GriddedLayout, ::Type{F}) where {F} = eltype(l) === F ? l : with_eltype(l, F)
_retype(x::Union{Tuple, NamedTuple}, ::Type{F}) where {F} = map(y -> _retype(y, F), x)
_retype(x, ::Type) = x

"The constructor a stage is rebuilt through, and the construction data it takes beyond a spec — its two layouts and its interior, or a chain's boundaries and interiors — retyped to `F`."
_rebuild_from(s::AbstractStage, ::Type{F}, interior) where {F} =
    (bundle, _retype(start_layout(s), F), _retype(end_layout(s), F), _retype(interior, F))
_rebuild_from(c::ChainStage, ::Type{F}, interior) where {F} =
    (ChainStage, _retype(boundaries(c), F), _retype(interior.interiors, F))

"`stage` rebuilt from `spec` around `interior` at buffer eltype `T`, back on the device it lives on."
function _rebuild(stage::AbstractStage, spec, ::Type{T}, interior = _component_interior(stage)) where {T}
    (ctor, data...) = _rebuild_from(stage, primal_eltype(T), interior)
    return _relocate_like(ctor(spec, data..., T), stage)
end

struct HhsLift end
const HhsLiftTag = typeof(ForwardDiff.Tag(HhsLift(), Float64))

"`stage` rebuilt with `ForwardDiff.Dual{tag, primal_eltype, n_dual}` buffers, carrying `n_dual` tangent directions."
function lift_jacobian(stage::AbstractStage; n_dual::Int=1, tag::Type=HhsLiftTag,
                       primal_eltype::Type=HouseholdStages.primal_eltype(eltype(stage)))
    return with_eltype(stage, ForwardDiff.Dual{tag, primal_eltype, n_dual})
end

# Reverse-mode adjoints #
#-----------------------#

"VJP of `backward!` w.r.t. `V_end`, `K · dV_start`, written into the stage's adjoint buffer `dV_end`."
backward_adjoint!(stage::AbstractStage, dV_start) =
    forward!(stage.scratch.dV_end, stage.kernel, dV_start; scratch = stage.scratch.kernel_scratch)

"VJP of `forward!` w.r.t. `Λ_start`, `Kᵀ · dΛ_end`, written into the stage's adjoint buffer `dΛ_start`."
forward_adjoint!(stage::AbstractStage, dΛ_end) =
    backward!(stage.scratch.dΛ_start, stage.kernel, dΛ_end; scratch = stage.scratch.kernel_scratch)

backward_adjoint!(stage::PointwiseScaleStage, dV_start) = (a = _scale(stage.kernel);         d = stage.scratch.dV_end;   @. d = a * dV_start)
forward_adjoint!(stage::PointwiseScaleStage, dΛ_end)    = (f = _forward_scale(stage.kernel); d = stage.scratch.dΛ_start; @. d = f * dΛ_end)

backward_adjoint!(chain::ChainStage, dV_start) =
    foldl((dV, s) -> backward_adjoint!(s, dV), components(chain); init = dV_start)

forward_adjoint!(chain::ChainStage, dΛ_end) =
    foldr((s, dΛ) -> forward_adjoint!(s, dΛ), components(chain); init = dΛ_end)

"Each factor's `backward_adjoint!` on its slice, written into the product's fused adjoint buffer `dV_fused`."
function backward_adjoint!(stage::ProductStage, dV_start)
    pdim   = axis_position(start_layout(stage), stage.spec.axis)
    dV_end = stage.buffer.dV_fused
    _foreach_factor(stage) do i, factor
        _factor_slice(dV_end, pdim, i) .= backward_adjoint!(factor, _factor_slice(dV_start, pdim, i))
    end
    return dV_end
end

"Each factor's `forward_adjoint!` on its slice, written into the product's fused adjoint buffer `dΛ_fused`."
function forward_adjoint!(stage::ProductStage, dΛ_end)
    pdim     = axis_position(start_layout(stage), stage.spec.axis)
    dΛ_start = stage.buffer.dΛ_fused
    _foreach_factor(stage) do i, factor
        _factor_slice(dΛ_start, pdim, i) .= forward_adjoint!(factor, _factor_slice(dΛ_end, pdim, i))
    end
    return dΛ_start
end
