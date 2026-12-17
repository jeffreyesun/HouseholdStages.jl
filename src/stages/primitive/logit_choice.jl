"""
Logit (Gumbel) choice over a discrete `axis` with friction `C[dest, origin]`:
`π(j|i,s) = softmax_j((−C[j,i] + V_end[j,s]) / ε)`. The cost is a constant matrix, a `FromEnv`, or a
closure `(; dep…[, env]) -> C` varying along a declared subset of axes (`+Inf` for an immobile group);
its origin and destination are the matrix's two dims, never kwargs.
"""
struct LogitChoiceStageSpec{Cmat, T} <: AbstractAxisStageSpec
    axis        :: Symbol
    cost_matrix :: Cmat          # C[dest, origin]: a Matrix, FromEnv, or closure (; dep…[, env]) -> C
    ε           :: T              # Gumbel scale (literal or FromEnv); ε < 0 gives a soft-min
end

LogitChoiceStageSpec(; axis::Symbol, cost_matrix, ε = 1.0) =
    LogitChoiceStageSpec(axis, Source{:matrix}(cost_matrix), ε)

@definestage LogitChoiceStage LogitChoiceStageSpec

tangent_grade(::LogitChoiceStageSpec) = :exact


# Gridded implementation #
#------------------------#

function allocate_kernel(spec::LogitChoiceStageSpec, ::Type{T}, start_layout::GriddedLayout,
                         end_layout::GriddedLayout) where {T}
    eψC    = dense_kernel(T, start_layout, end_layout, spec.axis, _eψC_source(spec))
    kernel = LogitChoiceKernel(eψC, allocate_buffer(end_layout, T),      # value_weight (dest side)
                                    allocate_buffer(start_layout, T))    # normalizer (origin side)
    return kernel
end

function allocate_scratch(spec::LogitChoiceStageSpec, ::Type{T}, start_layout::GriddedLayout,
                          end_layout::GriddedLayout) where {T}
    rowmax = zeros(T, Base.setindex(layout_size(end_layout), 1, axis_position(end_layout, spec.axis)))
    εf     = ScalarField(spec.ε, start_layout, T)
    return merge(io_scratch(start_layout, end_layout, T), (rowmax = rowmax, εf = εf))
end

fields(stage::LogitChoiceStage) = (kernel_field(stage.kernel), stage.scratch.εf)

solve_op(::LogitChoiceStage, env) = LogitSolveOp()

struct LogitSolveOp end

inputs(::LogitSolveOp, stage::LogitChoiceStage, V_end) =
    (stage.scratch.V_start, stage.kernel, V_end, stage.scratch.εf.data, stage.scratch.rowmax, stage.scratch.kernel_scratch)
granularity(::LogitSolveOp) = Val(:whole)
function (op::LogitSolveOp)(V_start, kernel, V_end, ε, rowmax, ks)
    (; eψC, value_weight, normalizer) = kernel
    @. value_weight = V_end / ε                                              # u = V_end/ε
    maximum!(rowmax, value_weight)                                          # m = maxⱼ u, the shift
    @. value_weight = exp(value_weight - rowmax)                            # exp(u − m) ∈ (0,1]
    backward!(normalizer, eψC, value_weight; scratch = ks)                  # normalizer = eψCᵀ·value_weight
    @. V_start = ε * (rowmax + log(normalizer))                             # the LSE
    return V_start
end



# Helpers #
#---------#

"The stored field's source, `exp(−C/ε)` at every dep combination; it reads `env` when the cost does or `ε` is a [`FromEnv`](@ref)."
function _eψC_source(spec::LogitChoiceStageSpec)
    cost, ε = spec.cost_matrix, spec.ε
    names   = declared_names(cost)                     # `matrix_field` checks them against the layout
    sel     = Val(names)
    # The cost's `[dest, origin]` fiber at the combination; the scale resolves against the same `env`.
    transform = nt -> (env = get(nt, :env, nothing);
                       exp.(.- evaluate(cost, _sel(sel, nt), env) ./ resolve(ε, env)))
    return Source{:matrix}(RuntimePayload(transform, names, reads_env(cost) || ε isa FromEnv))
end
