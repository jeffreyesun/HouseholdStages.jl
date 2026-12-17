# to_device / to_host — relocate a stage's data #
#===============================================#

"The relocation adaptor: `to` on every isbits-eltype array, never retyping, so an adaptor naming an eltype is refused."
struct MoveTo{T}
    to :: T
    MoveTo(to::T) where {T} = eltype(to) === Any ? new{T}(to) :
        error("to_device: `$to` names an eltype, but relocation never retypes; pass the bare adaptor.")
end

Adapt.adapt_storage(m::MoveTo, x::AbstractArray) = isbitstype(eltype(x)) ? adapt(m.to, x) : x
Adapt.adapt_structure(::MoveTo, f::Function) = f

function Adapt.adapt_structure(to, s::Source{Shape, Deps, Env}) where {Shape, Deps, Env}
    p = adapt(to, s.payload)
    return p === s.payload ? s : Source{Shape, Deps, Env}(p)
end
Adapt.adapt_structure(::MoveTo, f::Core.OpaqueClosure) = f
Adapt.adapt_structure(m::MoveTo, r::Base.RefValue{T}) where {T} = Base.RefValue{T}(adapt(m, r[]))

# Fields — the values, the grids a fill broadcasts over, and any array the source holds relocate.
"A field's values, grids and source arrays move, and `to` is recorded for the refills; an open data slot stays open."
function Adapt.adapt_structure(to, f::Field{Shape, Dims, S, A}) where {Shape, Dims, S, A}
    d = adapt(to, f.data)
    return Field{Shape, Dims}(adapt(to, f.source), d, adapt(to, f.grids), to, eltype(f);
                              slot = d isa A ? A : typeof(d))
end
Adapt.@adapt_structure FiberFace

# Kernels — each relocates its own data.
Adapt.@adapt_structure DenseKernel
Adapt.@adapt_structure DestinationField
Adapt.@adapt_structure ScatterKernel
Adapt.@adapt_structure InterpKernel
Adapt.@adapt_structure LogitChoiceKernel
Adapt.@adapt_structure GaussianRowKernel
Adapt.@adapt_structure MixingKernel
Adapt.@adapt_structure PointwiseScale
Adapt.@adapt_structure EntryKernel

Adapt.adapt_structure(to, s::S) where {S<:AbstractStage} =
    S.name.wrapper(s.spec, s.start_layout, s.end_layout,
                   adapt(to, s.kernel), adapt(to, s.scratch), adapt(to, s.cache), adapt(to, s.moments))

# Composites — relocate each bundled leaf, plus a product buffer's fused V/Λ, and rebundle.
Adapt.@adapt_structure ChainStageBuffer
Adapt.@adapt_structure ChainStage
Adapt.@adapt_structure ProductStageBuffer
Adapt.@adapt_structure ProductStage

"""
Relocate a constructed `stage` with an `Adapt` adaptor: `to_device(stage, CuArray)`. A stage whose
arrays already live where `to` would put them is returned as it stands, sharing them.
"""
to_device(stage::AbstractStage, to) = _resident(stage, to) ? stage : adapt(MoveTo(to), stage)

"Whether relocating with `to` would hand back the arrays `stage` already holds, asked of an empty probe."
function _resident(stage::AbstractStage, to)
    probe = similar(V_start_buffer(stage), ntuple(_ -> 0, ndims(V_start_buffer(stage))))
    return adapt(MoveTo(to), probe) === probe
end

_device_adaptor(A::AbstractArray) = typeof(A).name.wrapper

_stage_device(stage::AbstractStage) = _device_adaptor(V_start_buffer(stage))

"`built` moved onto the device `model` lives on, as it stands when already there."
_relocate_like(built::AbstractStage, model::AbstractStage) =
    _resident(built, _stage_device(model)) ? built : adapt(MoveTo(_stage_device(model)), built)

to_device(::AbstractStage, ::Function) =
    error("to_device(stage, f): pass an Adapt adaptor, as `to_device(stage, CuArray)`, not a mover function.")

"`to_device(stage, Array)`: the stage's arrays back on the host."
to_host(stage::AbstractStage) = to_device(stage, Array)
