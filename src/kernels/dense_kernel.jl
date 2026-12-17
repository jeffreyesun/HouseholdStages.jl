# Dense kernel — a MatrixField applied as a matrix multiply #
#===========================================================#
# `DenseKernel` owns a `MatrixField` and applies it: `forward! = K·`, `backward! = Kᵀ·`. Each verb is
# one op over the field's strata; a backing that reshapes to a fiber batch for free reaches the
# batched multiply as a `run_op!` method.
# `n_out ≠ n_in` is allowed: a row (`n_out = 1`) forgets the axis, a column (`n_in = 1`) introduces it.

using LinearAlgebra: transpose, mul!
using NNlib: batched_mul!, batched_transpose

struct DenseKernel{F}
    field :: F        # a MatrixField
end

Base.parent(k::DenseKernel) = k.field.data

operative_dim(k::DenseKernel) = operative_dim(k.field)

kernel_field(k::DenseKernel) = k.field

dense_kernel(::Type{T}, start_layout::GriddedLayout, end_layout::GriddedLayout, axis::Symbol, source) where {T} =
    DenseKernel(matrix_field(T, start_layout, end_layout, axis, source))

"The src-gather perm bringing `src`'s dims into `(axis, nondep…, dep…)` order, plus the nondep count."
function _gather_perm(adim::Integer, deps::NTuple{D, Int}, ::Val{N}) where {D, N}
    a = Int(adim)
    nondep = Int[p for p in 1:N if p != a && !(p in deps)]
    return ((a, nondep..., deps...), length(nondep))
end

# The two verbs as ops #
#----------------------#

"One stratum's `dest = mat · src`; the plan it carries serves the batched method."
struct DenseApplyOp{S}
    scratch :: S        # `kernel_scratch`'s gather plan; the per-stratum body has no use for it
end

granularity(::DenseApplyOp) = Val(:stratumwise)
(::DenseApplyOp)(dest, src, mat) = mul!(dest, mat, src)

"One stratum's `dest = matᵀ · src`."
struct DenseAdjointOp{S}
    scratch :: S
end

granularity(::DenseAdjointOp) = Val(:stratumwise)
(::DenseAdjointOp)(dest, src, mat) = mul!(dest, transpose(mat), src)

forward!(dest, k::DenseKernel, src; scratch) =
    run_op!(DenseApplyOp(scratch), dest, src, k.field; dims = operative_dim(k.field))
backward!(dest, k::DenseKernel, src; scratch) =
    run_op!(DenseAdjointOp(scratch), dest, src, k.field; dims = operative_dim(k.field))

"On a backing that reshapes to the `(n_out, n_in, n_dep)` batch for free: one batched multiply, no walk over the strata."
run_op!(op::DenseApplyOp, dest, src, field::MatrixField{<:Any, <:Any, <:DenseArray}; dims) =
    _dense_contract!(dest, src, field.data, op.scratch.gather_perm,
                     op.scratch.gather_in, op.scratch.gather_out, false)

run_op!(op::DenseAdjointOp, dest, src, field::MatrixField{<:Any, <:Any, <:DenseArray}; dims) =
    _dense_contract!(dest, src, field.data, op.scratch.gather_perm,
                     op.scratch.gather_in, op.scratch.gather_out, true)

"""Contract the compact fiber array `A` `(n_out, n_in, dep…)` — or `Aᵀ` under `transpose` — along the
operative axis of `src` into `dest`. `perm` gathers `src` into `(axis, nondep…, dep…)` order.
"""
function _dense_contract!(dest, src, A, perm, gathered_in, gathered_out, transpose::Bool)
    n_out = size(A, 1)
    n_in  = size(A, 2)
    n_dep = length(A) ÷ (n_in * n_out)
    n_src = transpose ? n_out : n_in
    n_dst = transpose ? n_in  : n_out
    n_other = length(src) ÷ (n_src * n_dep)
    if perm == ntuple(identity, ndims(src))           # axis already first: reshape, no gather
        in_mat  = reshape(src,  n_src, n_other, n_dep)
        out_mat = reshape(dest, n_dst, n_other, n_dep)
        _batched_matmul!(out_mat, A, in_mat, n_dep, transpose)
        return dest
    end
    # General case: gather src axis-first, contract, scatter back.
    src_g  = permutedims!(reshape(view(gathered_in, 1:length(src)),
                                  _gathered_shape(src, perm)), src, perm)
    in_mat = reshape(src_g, n_src, n_other, n_dep)
    out_g  = reshape(view(gathered_out, 1:(n_dst * n_other * n_dep)), n_dst, n_other, n_dep)
    _batched_matmul!(out_g, A, in_mat, n_dep, transpose)
    out_shape = Base.setindex(ntuple(i -> size(dest, perm[i]), Val(ndims(dest))), n_dst, 1)
    permutedims!(dest, reshape(out_g, out_shape), invperm(perm))
    return dest
end

# kernel_scratch — the gather plan #
#----------------------------------#

function kernel_scratch(k::DenseKernel, start_layout::GriddedLayout, end_layout::GriddedLayout,
                        ::Type{T}) where {T}
    f        = k.field
    gperm, _ = _gather_perm(operative_dim(f), dep_dims(f), Val(naxes(start_layout)))
    gsz = max(prod(layout_size(start_layout)), prod(layout_size(end_layout)))
    return (gather_perm = gperm, gather_in = zeros(T, gsz), gather_out = zeros(T, gsz))
end

# Shared dense-contraction helpers #
#----------------------------------#

_panel(X) = reshape(X, size(X, 1), size(X, 2))

function _batched_matmul!(out_mat, M, in_mat, n_dep::Int, transposed::Bool)
    if n_dep == 1                                     # one fiber: plain matrices, no batch
        Mmat = _panel(M)
        mul!(_panel(out_mat), transposed ? transpose(Mmat) : Mmat, _panel(in_mat))
        return out_mat
    end
    Mmats  = reshape(M, size(M, 1), size(M, 2), n_dep)
    Mbatch = transposed ? batched_transpose(Mmats) : Mmats
    batched_mul!(out_mat, Mbatch, in_mat)
    return out_mat
end

_gathered_shape(A, perm) = ntuple(i -> size(A, perm[i]), Val(ndims(A)))
