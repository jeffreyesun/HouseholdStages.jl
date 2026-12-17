# Individual agents along a transition path #
#===========================================#
#
# The forward operator carries a subpopulation across a period; this draws single agents through the
# same period kernels, so a path is the cells an agent occupies rather than the mass a cohort holds.

using Random: default_rng, rand

# Drawing through one component #
#-------------------------------#

_block_components(stage::ChainStage)    = components(stage)
_block_components(stage::AbstractStage) = (stage,)

"""One leaf's draw table: row `c` is the forward image of the one-hot at `c` less the image of zeros,
the leaf's own inflow; the row's total is the agent's survival.
"""
function _agent_rows(leaf::AbstractStage)
    src    = zeros(eltype(V_start_buffer(leaf)), layout_size(start_layout(leaf)))
    dest   = zeros(eltype(Λ_end_buffer(leaf)),  layout_size(end_layout(leaf)))
    forward!(dest, leaf.kernel, src; scratch=leaf.scratch.kernel_scratch)
    inflow = adapt(Array, copy(dest))

    rows = Matrix{eltype(inflow)}(undef, length(src), length(dest))
    for c in eachindex(src)
        fill!(src, zero(eltype(src)))
        src[c] = oneunit(eltype(src))
        forward!(dest, leaf.kernel, src; scratch=leaf.scratch.kernel_scratch)
        rows[c, :] = adapt(Array, dest) .- inflow
    end
    return rows
end

_draw_cell(rng, cumulative, p) = min(searchsortedfirst(cumulative, rand(rng) * p), length(cumulative))

"Draw each live agent in `at` through one leaf's rows, survival first; an agent whose draw fails rests at 0 from there on."
function _draw_through!(leaf::AbstractStage, at, rng)
    rows       = _agent_rows(leaf)
    totals     = vec(sum(rows; dims=2))
    cumulative = cumsum(rows; dims=2)
    for i in eachindex(at)
        cell = at[i]
        cell == 0 && continue
        at[i] = rand(rng) > totals[cell] ? 0 : _draw_cell(rng, view(cumulative, cell, :), totals[cell])
    end
    return at
end

_draw_through!(product::ProductStage, at, rng) =
    error("simulate_paths: a ProductStage draws no agents; its factors act at once on the levels of `$(product.spec.axis)`.")


# The simulation #
#----------------#

"""`n_agents` agents along `env_path`, start cells drawn from `Λ_0`, drawn through each period's
components in time order with the block solved at that period's `env`: `cells` is each agent's
linear index at each period start, 0 once exited; `within` its cell after each component.
"""
function simulate_paths(stage::AbstractStage, env_path::AbstractVector, n_agents::Int,
                        Λ_0::AbstractArray, V_T::AbstractArray; rng=default_rng())
    _assert_endomorphism(stage, "simulate_paths")
    T, K        = length(env_path), length(_block_components(stage))
    start       = cumsum(vec(Λ_0)) ./ sum(Λ_0)
    at          = [_draw_cell(rng, start, 1) for _ in 1:n_agents]
    (; hh_path) = _seat_path!(stage, env_path, V_T)

    cells, within = zeros(Int, n_agents, T+1), zeros(Int, n_agents, T, K+1)
    cells[:, 1] = at
    for t in 1:T
        within[:, t, 1] = at
        for (k, component) in enumerate(_block_components(hh_path[t]))
            _draw_through!(component, at, rng)
            within[:, t, k+1] = at
        end
        cells[:, t+1] = at
    end
    return (; cells, within)
end
