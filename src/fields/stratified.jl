# Stratified payload slicing #
#============================#
# A stratified operation runs one fiber op at every *stratum* — every combination of coordinates on
# the axes other than the operative one. A payload slices by type: anything of lower rank than the
# layout passes whole, a full-rank array has the operative dim coloned, and a matrix field or the
# `FiberFace` a GPU kernel receives in its place hands the op one `(n_out, n_in)` block.

_slice(payload, ::CartesianIndex, ::Val) = payload

function _slice(A::AbstractArray{T,N}, c::CartesianIndex{N}, ::Val{AD}) where {T, N, AD}
    return view(A, ntuple(d -> d == AD ? Colon() : _project(c[d], size(A, d)), Val(N))...)
end

function _slice(f::MatrixField{Dims}, c::CartesianIndex, ::Val) where {Dims}
    return view(f.data, :, :, ntuple(k -> c[Dims[k + 1]], Val(length(Dims) - 1))...)
end

"A matrix field's compact array and dep positions as an isbits value a device kernel takes; slices as the field does."
struct FiberFace{A, D}
    array    :: A
    dep_dims :: D
end

FiberFace(f::MatrixField) = FiberFace(f.data, dep_dims(f))

function _slice(f::FiberFace{A, NTuple{ND, Int}}, c::CartesianIndex, ::Val) where {A, ND}
    return view(f.array, :, :, ntuple(k -> c[f.dep_dims[k]], Val(ND))...)
end

_check_payload(f::FiberFace, dims::NTuple, ::Int) =
    @assert all(k -> size(f.array, 2 + k) == dims[f.dep_dims[k]], eachindex(f.dep_dims))

_project(i, n) = ifelse(n == 1, 1, i)

_strata(dims::NTuple{N,Int}, ::Val{AD}) where {N, AD} =
    CartesianIndices(ntuple(d -> d == AD ? 1 : dims[d], Val(N)))

check_payloads(dims::NTuple{N,Int}, adim::Int, payloads...) where {N} =
    (foreach(p -> _check_payload(p, dims, adim), payloads); nothing)

_check_payload(_, ::NTuple, ::Int) = nothing

function _check_payload(A::AbstractArray, dims::NTuple{N,Int}, adim::Int) where {N}
    @assert ndims(A) == N || ndims(A) == 1
    if ndims(A) == N
        @assert all(d -> d == adim || size(A, d) == dims[d] || size(A, d) == 1, 1:N)
    end
    return
end

_check_payload(f::MatrixField{Dims}, dims::NTuple, ::Int) where {Dims} =
    @assert all(k -> size(f.data, 2 + k) == dims[Dims[k + 1]], 1:length(Dims) - 1)

# The driver #
#------------#

_val(d::Val) = d
_val(d::Integer) = Val(Int(d))

"Apply the fiber op `f` at every stratum of `payloads`; the first payload is written and returned."
stratified!(f, payloads...; dims) = _stratified!(f, _val(dims), payloads...)

function _stratified!(f, adim::Val{AD}, payloads::Vararg{Any,K}) where {AD, K}
    out  = first(payloads)
    dims = size(out)
    check_payloads(dims, AD, payloads...)
    for c in _strata(dims, adim)
        f(map(p -> _slice(p, c, adim), payloads)...)
    end
    return out
end
