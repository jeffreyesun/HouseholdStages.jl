###########################################################################
# Lagos–Wright steady state — the monetary equilibrium at a money growth #
###########################################################################

# The only aggregate the block reads is Z, the real balances a seller's partner holds. Market
# clearing asks that the balances the block carries into the DM be Z itself. The CM's choice
# of z′ does not depend on Z, so the fixed point settles on its second solve. The checks are
# the paper's: the distribution entering the DM is degenerate, the DM quantity meets the
# first-order condition i = ασ·[u′(q)/g′(q) − 1] at the nominal rate i = (γ − β)/β, and
# inflation lowers q and welfare, the more so when buyers lack bargaining power.

include("model.jl")

using Printf

"The parameters with some fields changed."
with_params(p; kw...) = LagosWrightParams(; (f => getfield(p, f) for f in fieldnames(LagosWrightParams))..., kw...)


# The paper's closed forms #
#--------------------------#

"The slope `g′(q)` of the bargaining payment, with `c(q) = q`."
function payment_slope(q, p = lagos_wright_params)
    u, u1, u2 = dm_utility(q, p), dm_marginal(q, p), -p.η * (q + p.b)^(-p.η - 1)
    N, D   = p.θ * q * u1 + (1 - p.θ) * u, p.θ * u1 + 1 - p.θ
    N1, D1 = p.θ * (u1 + q * u2) + (1 - p.θ) * u1, p.θ * u2
    return (N1 * D - N * D1) / D^2
end

"""
The DM quantity solving the paper's first-order condition `i = ασ·[u′(q)/g′(q) − 1]`, by
bisection on `(0, q*]`; at `i = 0` it is the quantity under the Friedman rule.
"""
function foc_quantity(i, p = lagos_wright_params)
    gap(q) = dm_marginal(q, p) / payment_slope(q, p) - 1 - i / (p.α * p.σ)
    lo, hi = 1e-10, q_star(p)
    gap(hi) >= 0 && return hi
    for _ in 1:100
        mid = (lo + hi) / 2
        gap(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

"Welfare per period, `ασ·[u(q) − c(q)] + U(X*) − X*`, with the DM's quantity `q` and consumption of both goods scaled by `1 − Δ`."
flow_welfare(q, p = lagos_wright_params; Δ=0.0) =
    p.α * p.σ * (dm_utility((1 - Δ) * q, p) - dm_cost(q)) + p.B * log((1 - Δ) * p.B) - p.B

"""
The welfare cost of inflation: the share `Δ` of both goods agents would give up at the
Friedman rule's allocation to be indifferent with the allocation that buys `q`.
"""
function welfare_cost(q, p = lagos_wright_params)
    q_FR, target = foc_quantity(0.0, p), flow_welfare(q, p)
    lo, hi = 0.0, 0.5
    for _ in 1:100
        mid = (lo + hi) / 2
        flow_welfare(q_FR, p; Δ=mid) > target ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end


# Monetary steady state #
#-----------------------#

"""
Solve for the steady state at money growth `p.γ`: iterate on the aggregate balances `Z` until
the block carries `Z` into the DM. Returns `Z`, the DM quantity `q`, the stationary `(V, Λ)`
and the real-balance grid.
"""
function lagos_wright_steady_state(p = lagos_wright_params; Z_init=0.5, tol=1e-10, maxiter=10, verbosity=1)
    local V, Λ

    hh = lagos_wright_household(p)
    z  = axis_grid(start_layout(hh), :wealth)
    Z  = Z_init

    err = Inf
    iters = 0
    while err >= tol
        (; V, Λ, moments) = solve_steady_state_given_env!(hh, lagos_wright_env(Z, p.γ))
        err = abs(moments.Z_held - Z)
        Z   = moments.Z_held

        verbosity >= 2 && @printf "  Z = %.10f, |ΔZ| = %.2e\n" Z err
        iters += 1
        @assert iters <= maxiter
    end
    q = dm_quantity(Z, p)

    if verbosity >= 1
        i = (p.γ - p.β) / p.β
        near_Z = sum(Λ[abs.(z .- Z) .< z[2] - z[1], :])
        @printf "Lagos–Wright steady state (β = %.2f, ασ = %.2f, θ = %.2f, η = %.2f, γ = %.3f, i = %.4f)\n" p.β p.α * p.σ p.θ p.η p.γ i
        @printf "  ΣΛ (total mass)                     : %.10f\n" sum(Λ)
        @printf "  mass within one node of Z            : %.10f\n" near_Z
        @printf "  real balances Z                      : %.6f (q* costs %.6f)\n" Z payment(q_star(p), p)
        @printf "  DM quantity q: block / FOC / q*      : %.6f / %.6f / %.6f\n" q foc_quantity(i, p) q_star(p)
        @printf "  welfare (1−β)·∫V dΛ / closed form    : %.6f / %.6f\n" (1 - p.β) * sum(V .* Λ) flow_welfare(q, p)
        @printf "  least CM labour, a seller's B − d(Z) : %.6f\n" p.B - dm_payment(Z, p)
    end

    return (; Z, q, V, Λ, z)
end

"""
The steady state across money growth rates, for buyer bargaining power `θ = 1` and `θ = 0.5`:
the nominal rate, real balances, the block's DM quantity against the first-order condition's,
and the welfare cost of inflation against the Friedman rule.
"""
function inflation_table(p = lagos_wright_params; γs=(1.0, 1.02, 1.05, 1.10), θs=(1.0, 0.5), verbosity=1)
    rows = []
    for θ in θs, γ in γs
        pγ = with_params(p; θ, γ)
        (; Z, q) = lagos_wright_steady_state(pγ; verbosity=0)
        i = (γ - pγ.β) / pγ.β
        push!(rows, (; θ, γ, i, Z, q, q_foc=foc_quantity(i, pγ), Δ=welfare_cost(q, pγ)))
    end

    if verbosity >= 1
        println("\n  θ     γ−1     i        Z         q block   q FOC     |gap|      welfare cost")
        for r in rows
            @printf "  %.2f  %5.3f  %6.4f  %8.5f  %8.5f  %8.5f  %.2e  %6.3f%%\n" r.θ r.γ - 1 r.i r.Z r.q r.q_foc abs(r.q - r.q_foc) 100r.Δ
        end
    end
    return rows
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Lagos–Wright monetary steady state…")
    @time lagos_wright_steady_state()
    @time inflation_table()
end
