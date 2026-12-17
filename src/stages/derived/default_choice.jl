"""
Default choice (Eaton–Gersovitz; Chatterjee–Corbae–Nakajima–Ríos-Rull) — an [`ArgmaxStage`](@ref)
over a status `axis` scoring `−default_penalty` (a number or a `(; env)` closure) at `default_index`
and `0` elsewhere, with moves gated by `avail(; before, after)` on the axis levels.
"""
function DefaultStage(layout::GriddedLayout; axis::Symbol=:status,
                      default_index::Int=2, default_penalty=0.0,
                      avail = (; before, after) -> true)
    dflt = axis_grid(layout, axis)[default_index]
    pen  = Source{:scalar}(default_penalty)
    # The pairwise reward: `-penalty` on a move into default, `0` on any other allowed move.
    payoff = nt -> avail(before = nt.before, after = nt.after) ?
                   (nt.after == dflt ? -evaluate(pen, (;), get(nt, :env, nothing)) : 0.0) : -Inf
    return ArgmaxStage(layout; axis = axis, reward = RuntimePayload(payoff, (:before, :after), reads_env(pen)))
end
