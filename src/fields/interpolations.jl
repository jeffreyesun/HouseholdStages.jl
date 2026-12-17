# Interpolation Helpers #
#=======================#

# The two-node lottery and the relocation fiber ops built on it: a cell sent to a real-valued
# position `x` splits its mass between the grid nodes bracketing `x`, with weight
# `w = (g[hi] - x)/(g[hi] - g[lo])` on the lower node.

# The two-node lottery #
#----------------------#

"The two nodes bracketing `x`; past either end, that endpoint twice."
@inline function _interp_bracket(x, grid, n)
    x < grid[1] && return (Int32(1), Int32(1))
    x > grid[n] && return (Int32(n), Int32(n))
    j = clamp(searchsortedlast(grid, x), 1, max(n - 1, 1))
    return (Int32(j), Int32(min(j + 1, n)))
end

"The weight on `lo` that gives the pair mean `x`."
@inline _interp_share(x, grid, lo, hi) = (grid[hi] - x) / (grid[hi] - grid[lo])

# Relocation fiber ops #
#----------------------#

struct SeatInterpOp end
function (::SeatInterpOp)(lo, hi, x, g)
    n = length(g)
    @inbounds for i in eachindex(x)
        lo[i], hi[i] = _interp_bracket(_frz(x[i]), g, n)
    end
    return lo
end

struct LotteryScatterOp end
function (::LotteryScatterOp)(λout, λin, lo, hi, x, g)
    fill!(λout, zero(eltype(λout)))
    @inbounds for i in eachindex(λin)
        m = λin[i]
        iszero(m) && continue
        l = lo[i]; h = hi[i]
        if l == h
            λout[l] += m
        else
            w = _interp_share(x[i], g, l, h)
            λout[l] += m * w
            λout[h] += m * (1 - w)
        end
    end
    return λout
end

"The transpose of [`LotteryScatterOp`](@ref); at a `-Inf` node the position takes that node's value if it sits on it, else the larger of the two."
struct LotteryGatherOp end
function (::LotteryGatherOp)(vin, vout, lo, hi, x, g)
    @inbounds for i in eachindex(vin)
        l = lo[i]; h = hi[i]
        a = vout[l]; b = vout[h]
        vin[i] = l == h                                ? a :
                 (_frz(a) == -Inf) | (_frz(b) == -Inf) ?
                     (_frz(x[i]) == g[l] ? a : _frz(x[i]) == g[h] ? b : max(a, b)) :
                 ((b - a) / (g[h] - g[l])) * (x[i] - g[l]) + a
    end
    return vin
end

struct NearestScatterOp end
function (::NearestScatterOp)(λout, λin, policy)
    fill!(λout, zero(eltype(λout)))
    for i in eachindex(λin)
        mass = λin[i]
        iszero(mass) || (λout[policy[i]] += mass)
    end
    return λout
end

struct NearestGatherOp end
function (::NearestGatherOp)(vin, vout, policy)
    for i in eachindex(vin)
        vin[i] = vout[Int(policy[i])]
    end
    return vin
end
