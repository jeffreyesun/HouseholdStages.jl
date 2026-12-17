"No-op stage: the identity transition on both V and Λ."
@kwdef struct IdentityStageSpec <: AbstractPointwiseStageSpec end

@definestage IdentityStage IdentityStageSpec


# Gridded implementation #
#------------------------#

allocate_kernel(::IdentityStageSpec, ::Type, ::GriddedLayout, ::GriddedLayout) = I

