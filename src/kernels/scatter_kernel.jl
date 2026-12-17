# ScatterKernel — the discrete single-destination transition #
#============================================================#
# Each cell sends all its mass to a per-cell integer grid index on the contracted axis: `K` is a 0/1
# selection and `Kᵀ` gathers from that point.

struct ScatterKernel{D<:DestinationField}
    dest :: D
end

ScatterKernel(destinations::AbstractArray, axis) = ScatterKernel(DestinationField(destinations, axis))

destinations(k::ScatterKernel) = k.dest.destinations
_kaxis(k::ScatterKernel) = k.dest.axis
operative_dim(k::ScatterKernel) = _dim(k.dest.axis)

forward!(dest, k::ScatterKernel, src; scratch) =
    stratified!(NearestScatterOp(), dest, src, destinations(k); dims=_kaxis(k))
backward!(dest, k::ScatterKernel, src; scratch) =
    stratified!(NearestGatherOp(), dest, src, destinations(k); dims=_kaxis(k))
