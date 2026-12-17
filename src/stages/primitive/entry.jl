"""
Entry stage: the forward push is `Λ_end = Λ_start + g`, the backward the identity on V. `entry` is
any `ScalarField` source — a scalar for a uniform inflow, a `FromEnv`, a layout-shaped entry
distribution, or a `(; dep…[, env])` closure for a targeted inflow. Mass is not conserved: the
population grows by `Σg` each pass.
"""
struct EntryStageSpec{G} <: AbstractPointwiseStageSpec
    entry :: G
end

EntryStageSpec(; entry) = EntryStageSpec(Source{:scalar}(entry))

@definestage EntryStage EntryStageSpec


# Gridded implementation #
#------------------------#

allocate_kernel(spec::EntryStageSpec, ::Type{T}, start_layout::GriddedLayout, ::GriddedLayout) where {T} =
    EntryKernel(ScalarField(spec.entry, start_layout, T))

fields(stage::EntryStage) = (stage.kernel.g,)


backward_adjoint!(stage::EntryStage, dV_start) = copyto!(stage.scratch.dV_end, dV_start)
forward_adjoint!(stage::EntryStage, dΛ_end)    = copyto!(stage.scratch.dΛ_start, dΛ_end)
