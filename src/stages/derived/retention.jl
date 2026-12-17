"""
Retention — a [`MixingStage`](@ref) with `K_A = I`: pay a convex cost to hold a `θ` share of each
cell in place instead of sending it through `exit_kernel`. The `cost` shape, its `cost_scale` and
`nscan` are [`MixingStage`](@ref) keywords, passed through here.
"""
RetentionStage(layout::GriddedLayout; axis::Symbol, exit_kernel, kwargs...) =
    MixingStage(layout; axis, K_A = Matrix{eltype(layout)}(I, _axis_size(layout, axis), _axis_size(layout, axis)),
                K_B = exit_kernel, kwargs...)
