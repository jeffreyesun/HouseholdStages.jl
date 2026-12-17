"""
Two-sided diagonal scale: `V_start = backward · V_end` and `Λ_end = forward · Λ_start`. Each of
`backward`/`forward` is a `Real` or a `FromEnv` marker resolving at run time to a scalar or a
conformal array; `forward` defaults to `backward`.
"""
@kwdef struct PointwiseScaleSpec{A, F} <: AbstractPointwiseStageSpec
    backward :: A = 1.0
    forward  :: F = backward
end

@definestage PointwiseScaleStage PointwiseScaleSpec


# Gridded implementation #
#------------------------#

allocate_kernel(spec::PointwiseScaleSpec, ::Type{T}, start_layout::GriddedLayout, ::GriddedLayout) where {T} =
    PointwiseScale(ScalarField(spec.backward, start_layout, T), ScalarField(spec.forward, start_layout, T))

fields(stage::PointwiseScaleStage) = (stage.kernel.a, stage.kernel.f)
