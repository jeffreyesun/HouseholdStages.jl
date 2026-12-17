"""
Deterministic transition along one named continuous grid `axis`: each cell moves to the position
`destination(; ax…[, env])` on that grid — backward interpolates `V_end` there, forward splits the
cell's mass over the two bracketing points (Young's method). A destination past either end clamps.
"""
struct DeterministicContinuousStageSpec{F} <: AbstractAxisStageSpec
    destination :: F
    axis        :: Symbol
end

DeterministicContinuousStageSpec(; destination, axis::Symbol) =
    DeterministicContinuousStageSpec(Source{:scalar}(destination), axis)

@definestage DeterministicContinuousStage DeterministicContinuousStageSpec

tangent_grade(::DeterministicContinuousStageSpec) = :exact_ae


# Gridded implementation #
#------------------------#

allocate_kernel(spec::DeterministicContinuousStageSpec, ::Type{T}, start_layout::GriddedLayout,
                ::GriddedLayout) where {T} =
    InterpKernel(zeros(T, layout_size(start_layout)), Val(axis_position(start_layout, spec.axis)))

allocate_cache(spec::DeterministicContinuousStageSpec, ::Type{T}, start_layout::GriddedLayout,
               ::GriddedLayout) where {T} =
    (destination = ScalarField(spec.destination, start_layout, T),)

fields(stage::DeterministicContinuousStage) = (stage.cache.destination,)

function reseat!(stage::DeterministicContinuousStage)
    destinations(stage.kernel) .= stage.cache.destination.data
    seat_interp!(stage.kernel, stage.scratch.kernel_scratch.dest_grid)
    return nothing
end

