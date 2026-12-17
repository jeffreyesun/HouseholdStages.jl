"""
Argmax over one named choice `axis`: each origin cell takes the destination `a` maximising
`reward[a, origin] + V_end[a]`. `reward` is a matrix source `M[destination, origin]` — a `Matrix`, a
`FromEnv`, or a `(; dep…[, env]) -> M` closure; a payoff on the transition itself declares `before`
and `after` beside its axes and is seated at stage build. A non-finite entry marks that action
unavailable, and an origin with no available action keeps `typemin` and policy index 1. Carries no
discount.
"""
struct ArgmaxStageSpec{R} <: AbstractAxisStageSpec
    reward :: R
    axis   :: Symbol
end

ArgmaxStageSpec(; reward, axis::Symbol) = ArgmaxStageSpec(Source{:matrix}(reward), axis)

@definestage ArgmaxStage ArgmaxStageSpec

tangent_grade(::ArgmaxStageSpec) = :wrong_object


# Gridded implementation #
#------------------------#

allocate_kernel(spec::ArgmaxStageSpec, ::Type, start_layout::GriddedLayout, ::GriddedLayout) =
    ScatterKernel(zeros(Int, layout_size(start_layout)), Val(axis_position(start_layout, spec.axis)))

allocate_scratch(spec::ArgmaxStageSpec, ::Type{T}, start_layout::GriddedLayout,
                 end_layout::GriddedLayout) where {T} =
    merge(io_scratch(start_layout, end_layout, T),
          (U = matrix_field(T, start_layout, end_layout, spec.axis, spec.reward),))

fields(stage::ArgmaxStage) = (stage.scratch.U,)

solve_op(::ArgmaxStage, env) = BruteSolveOp()

"The `(max, +)` scan of every action per origin, one stratum at a time."
struct BruteSolveOp end
(::BruteSolveOp)(Vs_col, pol_col, Vc_col, u_slice) = _brute_walk!(Vs_col, pol_col, Vc_col, u_slice)

inputs(::BruteSolveOp, stage::ArgmaxStage, V_end) =
    (stage.scratch.V_start, destinations(stage.kernel), V_end, stage.scratch.U)
granularity(::BruteSolveOp) = Val(:stratumwise)

# Host arrays with a dep-free reward and a block below the operative axis take the fused unit-stride
# scan over the whole buffer; every other shape stratifies the walk.
function run_op!(op::BruteSolveOp, V_start::Array, policy::Array, V_end::Array, U::MatrixField;
                 dims::Val{AD}) where {AD}
    pre = prod(size(V_start)[1:AD-1]; init = 1)
    if isempty(dep_dims(U)) && pre > 1
        n_start, n_end = size(V_start, AD), size(V_end, AD)
        _brute_smallaxis!(V_start, policy, V_end, reshape(U.data, n_end, n_start), pre, n_start, n_end)
    else
        stratified!(op, V_start, policy, V_end, U; dims)
    end
    return
end

persisted(stage::ArgmaxStage) = (; destinations = destinations(stage.kernel))



# Helpers #
#---------#

# The best-so-far comparison runs on the primal (`_frz`) while the stored value keeps its tangents.
function _brute_walk!(Vs_col, pol_col, Vc_col, u_slice)
    T = eltype(Vs_col)
    @inbounds for s in 1:length(Vs_col)
        best_v = typemin(T); best_p = _frz(best_v); best_a = 1
        for a in 1:length(Vc_col)
            v  = u_slice[a, s] + Vc_col[a]
            vp = _frz(v)
            vp > best_p && (best_p = vp; best_v = v; best_a = a)
        end
        Vs_col[s] = best_v; pol_col[s] = best_a
    end
    return
end

function _brute_smallaxis!(V_start, policy, V_end, u, pre::Int, n_start::Int, n_end::Int)
    T    = eltype(V_start)
    post = length(V_start) ÷ (pre * n_start)
    Vs = reshape(V_start, pre, n_start, post)
    Ve = reshape(V_end,   pre, n_end,   post)
    P  = reshape(policy,  pre, n_start, post)
    @inbounds for p in 1:post, s in 1:n_start
        @simd for i in 1:pre
            Vs[i, s, p] = typemin(T)
            P[i, s, p]  = 1
        end
        for a in 1:n_end
            uas = u[a, s]
            isfinite(uas) || continue             # skip an unavailable action
            @simd for i in 1:pre
                v      = uas + Ve[i, a, p]
                better = _frz(v) > _frz(Vs[i, s, p])
                Vs[i, s, p] = ifelse(better, v, Vs[i, s, p])
                P[i, s, p]  = ifelse(better, a, P[i, s, p])
            end
        end
    end
    return
end
