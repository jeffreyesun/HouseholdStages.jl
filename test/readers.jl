# Readers of what a leaf persisted, shared by the test files that read a choice outside a moment
# (they run in the same module scope).

using HouseholdStages: dep_dims, operative_dim

"The level each cell chose along `axis`: the end grid read at the destination index the choice persists."
chosen_level(stage, axis) = axis_grid(end_layout(stage), axis)[Array(persisted(stage).destinations)]

"""
The choice probabilities `π(j | i, s)` the seated logit kernel carries: shaped like the start layout
in the origin `i` and the off-axis state `s`, with the destination `j` appended as a trailing axis.
"""
function logit_probs(stage)
    (; eψC, value_weight, normalizer) = stage.kernel
    adim, ddims = operative_dim(eψC.field), dep_dims(eψC.field)
    weights = parent(eψC)                                             # exp(−C/ε): (dest, origin, dep…)
    n_end   = size(value_weight, adim)
    probs   = similar(normalizer, size(normalizer)..., n_end)
    for j in 1:n_end, cell in CartesianIndices(normalizer)
        state = Tuple(cell)
        probs[cell, j] = weights[j, state[adim], map(d -> state[d], ddims)...] *
                         value_weight[Base.setindex(state, j, adim)...] / normalizer[cell]
    end
    return probs
end
