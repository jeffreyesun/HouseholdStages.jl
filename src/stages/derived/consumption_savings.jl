"""
Consumption-savings choice — a [`ContinuousArgmaxStage`](@ref) on the `axis` grid picking
next-period wealth `a'` to maximise `utility(; c, axes…[, env]) + β·V_end(a')`, `c` this period's
wealth minus `a'`, `c ≤ 0` masked out; the utility is supermodular unless `skip_monotonicity_check`.
`method` places the choice off the grid: `:parabola` (default) the walk's vertex; `:egm` the
endogenous-grid solve under `CRRA(σ)`, refusing a continuation not increasing and concave unless
`skip_concavity_check`; `:auto` the endogenous grid where every stratum passes, else the parabola.
"""
function ConsumptionSavingsStage(start_layout::GriddedLayout,
                                 end_layout::GriddedLayout = start_layout; β, utility,
                                 axis::Symbol=:wealth,
                                 skip_monotonicity_check::Bool=false,
                                 method::Symbol=:parabola,
                                 skip_concavity_check::Bool=false)
    return ContinuousArgmaxStage(start_layout, end_layout; reward = _consumption_reward(utility), axis,
                                 skip_monotonicity_check = skip_monotonicity_check || method === :egm,
                                 scan_unless_supermodular = method === :auto,
                                 refinement = _savings_refinement(method, utility, skip_concavity_check)) ∘
           TimeDiscountingStage(end_layout; β)
end

"The consumption moment of a savings choice, cash on hand on `axis` less the destination: `with_moments(save; C = at_start(consumption()))`."
function consumption(; axis::Symbol=:wealth)
    return _cash_less_destination(Val(axis))
end


# Helpers #
#---------#

"The consumption integrand with `axis` a type parameter, so reading it in a cell is a field access fixed at compile time."
_cash_less_destination(::Val{axis}) where {axis} =
    RuntimePayload(nt -> nt[axis] - nt.cell.destinations, (axis, :cell), false)

"`utility(; c = before − after, axes…[, env])`, `typemin` where `c ≤ 0`."
function _consumption_payoff(utility, nt::NamedTuple)
    c        = nt.before - nt.after
    feasible = c > 0
    cc       = feasible ? c : oneunit(c)                    # dummy consumption when infeasible, to keep the utility's return type
    u        = utility(; c = cc, Base.structdiff(nt, NamedTuple{(:before, :after)})...)
    return feasible ? u : typemin(typeof(u))
end

"The reward seated: `c` and `env` drop out of the utility's declared names, and `before`/`after`, consumed into `c`, are reported as its own."
function _consumption_reward(utility)
    names, envd = declared_names_env(utility; drop = (:c,), prefix = (:before, :after))
    return RuntimePayload(nt -> _consumption_payoff(utility, nt), names, envd)
end

"The refinement `method` names; `:auto` without an inverse marginal is `:parabola`."
function _savings_refinement(method::Symbol, utility, skip_concavity_check::Bool)
    method in (:parabola, :egm, :auto) ||
        error("ConsumptionSavingsStage: `method = $(QuoteNode(method))`; the choices are `:parabola`, `:egm` and `:auto`.")
    skip_concavity_check && method !== :egm &&
        error("ConsumptionSavingsStage: `skip_concavity_check` skips the `:egm` solve's guard; `method = $(QuoteNode(method))` has none to skip.")
    (method === :parabola || method === :auto && !(utility isa CRRA)) && return ParabolicVertex()
    utility isa CRRA ||
        error("ConsumptionSavingsStage: `method = :egm` needs a utility with an inverse marginal, `CRRA(σ)`; got $(typeof(utility)).")
    return EGM(utility, method === :auto ? :parabola : skip_concavity_check ? :solve : :refuse)
end


# The endogenous-grid solve #
#---------------------------#

"The savings choice solved on the endogenous grid under a utility with `marginal_inverse`; a continuation not increasing and concave meets `nonconcave`: `:refuse`, `:solve` with the breaking nodes dropped, or `:parabola`."
struct EGM{U}
    utility    :: U
    nonconcave :: Symbol
end

"The endogenous-grid solve on one stratum: the policy, its bracketing bins, then `u(x − a')` plus the continuation at that lottery."
function (op::CaCSolveOp{<:EGM})(vsfib, lo, hi, pfib, vfib, face, dest_grid, origin_grid, bestk)
    u = op.refinement.utility
    _egm_policy!(pfib, u, vfib, dest_grid, origin_grid)
    SeatInterpOp()(lo, hi, pfib, dest_grid)
    LotteryGatherOp()(vsfib, vfib, lo, hi, pfib, dest_grid)
    for i in eachindex(vsfib)
        vsfib[i] += u(; c = origin_grid[i] - pfib[i])
        isfinite(_frz(vsfib[i])) || (vsfib[i] = typemin(eltype(vfib)))
    end
    return vsfib
end

"Check the continuation on the host, then solve every stratum on the endogenous grid, or as `nonconcave` says where the check breaks."
function run_op!(op::CaCSolveOp{<:EGM}, vsfib, lo, hi, pfib, vfib, face, dest_grid, origin_grid,
                 bestk; dims)
    nonconcave = op.refinement.nonconcave
    broken = nonconcave === :solve ? nothing : _egm_break(vfib, dest_grid, dims)
    broken === nothing || nonconcave === :parabola || error(
        "ConsumptionSavingsStage: the EGM solve needs the continuation concave and increasing; at stratum ",
        broken[1], " its marginal breaks that at node ", broken[2], ". Pass `skip_concavity_check = true` to solve despite it.")
    solve = broken === nothing ? op : CaCSolveOp(ParabolicVertex(), op.walk!)
    return _run_op!(granularity(solve), solve, vsfib, lo, hi, pfib, vfib, face, dest_grid, origin_grid,
                    bestk; dims)
end

@inline _egm_marginal(v, g, j, n = length(g)) =
    (v[min(j + 1, n)] - v[max(j - 1, 1)]) / (g[min(j + 1, n)] - g[max(j - 1, 1)])

"""The first node from `t` whose marginal is positive and, to the slack, not above `mp`: its index, the
cash on hand `g[s] + (u')⁻¹(m)` from which saving `g[s]` is optimal, and its marginal; `n + 1` past the grid.
"""
@inline function _egm_next(u, v, g, t, mp, slack)
    for s in t:length(g)
        m = _egm_marginal(v, g, s)
        p = _frz(m)
        0 < p ≤ mp + slack * (1 + abs(p) + abs(mp)) &&
            return (s, g[s] + (isfinite(p) ? marginal_inverse(u, m) : zero(m)), p)
    end
    return (length(g) + 1, zero(slack), mp)
end

"The policy on one stratum: the joined nodes' cash on hand ascends, so one pointer brackets each origin and interpolates its destination, `g[1]` below the first node, the last past the last."
function _egm_policy!(p, u::U, v, g, x) where {U}    # `U` specializes on the utility, which is only passed on
    n, slack  = length(g), _guard_slack(eltype(v))
    j, xj     = 0, zero(slack)
    k, xk, mk = _egm_next(u, v, g, 1, oftype(slack, Inf), slack)
    @inbounds for i in eachindex(x)
        while k ≤ n && _frz(xk) ≤ _frz(x[i])
            j, xj = k, xk
            k, xk, mk = _egm_next(u, v, g, k + 1, mk, slack)
        end
        p[i] = j == 0 ? g[1] : k > n ? g[j] : g[j] + (x[i] - xj) * (g[k] - g[j]) / (xk - xj)
    end
    return p
end

"The first stratum and node where a finite marginal is negative or rises above the previous finite one, or `nothing`; a device-resident continuation is checked on a host copy."
function _egm_break(V_end, g, adim::Val)
    Ve    = V_end isa Array ? V_end : Array(V_end)
    slack = _guard_slack(eltype(Ve))
    for c in _strata(size(Ve), adim)
        v, mp = _slice(Ve, c, adim), oftype(slack, Inf)
        for j in eachindex(g)
            m = _frz(_egm_marginal(v, g, j))
            isfinite(m) || continue
            -slack * (1 + abs(m)) ≤ m ≤ mp + slack * (1 + abs(m) + abs(mp)) || return (Tuple(c), j)
            mp = m
        end
    end
    return nothing
end
