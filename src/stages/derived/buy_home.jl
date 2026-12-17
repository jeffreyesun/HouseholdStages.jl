"""
The homebuying choice — an [`ArgmaxStage`](@ref) in which a cell at the renter level
(`renter_index`, default `1`) may choose any level of the housing `axis`, while an owner may only
keep its own. No money moves here.
"""
function BuyHomeStage(layout::GriddedLayout; axis::Symbol=:h, renter_index::Int=1)
    renter = axis_grid(layout, axis)[renter_index]
    avail  = (origin, destination) -> origin == renter || destination == origin
    return ArgmaxStage(layout; axis = axis, reward = _gate_reward(avail))
end
