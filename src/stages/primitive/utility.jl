"""
State-only flow utility: `V_start = u .+ V_end`, identity on Λ. `utility` is any `ScalarField`
source — a scalar, a `FromEnv`, a `(; dep…[, env])` closure varying along a subset of the axes, or a
layout-shaped array.
"""
struct UtilityStageSpec{F} <: AbstractPointwiseStageSpec
    utility :: F
end

UtilityStageSpec(; utility) = UtilityStageSpec(Source{:scalar}(utility))

@definestage UtilityStage UtilityStageSpec


# Gridded implementation #
#------------------------#

allocate_kernel(::UtilityStageSpec, ::Type, ::GriddedLayout, ::GriddedLayout) = I

allocate_cache(spec::UtilityStageSpec, ::Type{T}, l::GriddedLayout, ::GriddedLayout) where {T} = (payoff = ScalarField(spec.utility, l, T),)

fields(stage::UtilityStage) = (stage.cache.payoff,)

solve_op(::UtilityStage, env) = UtilityAddOp()

struct UtilityAddOp end

inputs(::UtilityAddOp, stage::UtilityStage, V_end) = (stage.scratch.V_start, stage.cache.payoff.data, V_end)
granularity(::UtilityAddOp) = Val(:whole)
(op::UtilityAddOp)(V_start, payoff, V_end) = (V_start .= payoff .+ V_end)

