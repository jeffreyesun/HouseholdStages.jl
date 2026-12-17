"""
Rule cells out of the state space — a [`UtilityStage`](@ref) with flow utility `-Inf` on infeasible
cells and `0` elsewhere; the forward pass is the identity on Λ. `infeasible` is an
`AbstractArray{Bool}` of layout shape or a predicate `(; ax…[, env]) -> Bool` re-evaluated at every
`backward!`.
"""
function BorrowingConstraintStage(layout::GriddedLayout; infeasible)
    if infeasible isa AbstractArray{Bool}
        size(infeasible) == layout_size(layout) || throw(DimensionMismatch("infeasible mask must match layout shape"))
        return UtilityStage(layout; utility = ifelse.(infeasible, -Inf, 0.0))
    else
        pred  = Source{:scalar}(infeasible)
        names = declared_names(pred)
        sel   = Val(names)
        # Flow utility `-Inf` where the predicate source holds at the combination, `0` elsewhere.
        masked = nt -> evaluate(pred, _sel(sel, nt), get(nt, :env, nothing)) ? -Inf : 0.0
        return UtilityStage(layout; utility = RuntimePayload(masked, names, reads_env(pred)))
    end
end
