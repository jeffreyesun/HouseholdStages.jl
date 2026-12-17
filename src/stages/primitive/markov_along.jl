"""
Markov transition along one named `axis`. `transition_matrix` supplies the column-stochastic
`K[to, from] = P(from → to)` — a constant `Matrix`, a `FromEnv`, or a `(; dep…[, env]) -> K` closure
varying it along a declared subset of axes. The stored kernel is `[to, from]`, as given.
"""
struct MarkovStageSpec{Tm} <: AbstractAxisStageSpec
    transition_matrix :: Tm
    axis              :: Symbol
end

MarkovStageSpec(; transition_matrix, axis::Symbol) =
    MarkovStageSpec(Source{:matrix}(transition_matrix), axis)

@definestage MarkovStage MarkovStageSpec

tangent_grade(::MarkovStageSpec) = :exact


# Gridded implementation #
#------------------------#

function allocate_kernel(spec::MarkovStageSpec, ::Type{T}, start_layout::GriddedLayout,
                         end_layout::GriddedLayout) where {T}
    return dense_kernel(T, start_layout, end_layout, spec.axis, spec.transition_matrix)
end

fields(stage::MarkovStage) = (kernel_field(stage.kernel),)

