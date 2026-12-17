###########################################################
# Díaz and Luengo-Prado (2008) — partial-equilibrium steady state #
###########################################################

# Rates and the house price are exogenous: the outer loop is one inner V/Λ solve.
# The driver reads the buy and sell rates and the down-payment threshold off the
# choice moments that `DownPayment` reports by cell, and computes each owner's
# user cost of housing from the block's end-of-period masses by (wealth, h).
# A second solve with no transaction costs shows the inaction they create.

include("model.jl")

using Printf


# Distribution readouts #
#-----------------------#

"""
Vectors of the wealth, tenure-index and income-index coordinates of every `(wealth, h, income)`
cell, in the order `vec` gives the stationary Λ and the `by = (:wealth, :h, :income)` moments.
"""
function coordinate_vectors(p)
    lay = dlp_layout(p)
    a, h, y = axis_grid(lay, :wealth), axis_grid(lay, :h), axis_grid(lay, :income)
    idx = vec(CartesianIndices((length(a), length(h), length(y))))
    return getindex.(Ref(a), getindex.(idx, 1)), getindex.(idx, 2), getindex.(idx, 3)
end

"Extremum `f` of `x`, or NaN when `x` is empty."
extremum_or_nan(f, x) = isempty(x) ? NaN : f(x)

"Weighted quantile of `x` under weights `m`."
function weighted_quantile(x, m, τ)
    o = sortperm(x)
    c = cumsum(m[o]) ./ sum(m)
    return x[o][findfirst(≥(τ), c)]
end

"""
Per-period user cost of housing, as a share of the home's value, for each owner cell: maintenance,
the mortgage rate on the debt-financed share (LTV) and the saving rate on the equity share, plus the
transaction costs amortised over the expected holding period (1 / the owners' sell rate).
"""
user_cost(a, h, sell_rate, p) =
    (ltv = min(max(-a, 0.0) / (p.q * h), 1.0);
     p.δ + p.r_m * ltv + p.r * (1 - ltv) + (p.φ_b + p.φ_s) * sell_rate)


# Steady state #
#--------------#

"""
Solve the rent-or-own steady state and return its moments, the per-period buy and sell rates,
the down-payment threshold by income, ownership by net worth and the user-cost distribution.
"""
function diaz_luengo_prado_steady_state(p = diaz_luengo_prado_params; verbosity = 1)
    hh  = diaz_luengo_prado_household(p)
    res = solve_steady_state_given_env!(hh, diaz_luengo_prado_env(p))
    m   = res.moments
    A, H, Y = coordinate_vectors(p)
    hs = p.h_sizes

    # Tenure choices, from the moments on the distribution leaving the choice (A is cash on hand).
    # A cell's buy share is buying / choosing; thresholds use populated cells only.
    buying, moving, choosing = vec(m.buying), vec(m.moving), vec(m.choosing)
    renter, owner = H .== 1, H .> 1
    buy_rate  = sum(buying) / sum(choosing[renter])
    sell_rate = sum(moving[owner]) / sum(choosing[owner])
    buys      = (choosing .> 1e-10) .& (buying .> 0.5 .* choosing)
    populated = choosing .> 1e-10
    threshold = [extremum_or_nan(minimum, A[renter .& (Y .== l) .& buys]) for l in eachindex(p.y_grid)]
    top_cash  = [extremum_or_nan(maximum, A[renter .& (Y .== l) .& populated]) for l in eachindex(p.y_grid)]
    down_small = (p.θ + p.φ_b) * p.q * hs[2]

    # Ownership by net worth a + q·h and by income, from the block's masses by (wealth, h) and income.
    a_grid   = axis_grid(dlp_layout(p), :wealth)
    NWg      = a_grid .+ p.q .* hs'
    nw_edges = [-Inf, 0.5, 1.5, 3.0, 6.0, Inf]
    own_by_nw = [sum(m.own_mass_by_wealth_h[(NWg .>= nw_edges[b]) .& (NWg .< nw_edges[b+1])]) /
                 sum(m.mass_by_wealth_h[(NWg .>= nw_edges[b]) .& (NWg .< nw_edges[b+1])]) for b in 1:5]
    own_by_y  = m.own_mass_by_income ./ m.mass_by_income

    # User cost across owners, on the (wealth, h) grid with h > 0.
    hs_own = hs[2:end]
    uc  = vec(user_cost.(a_grid, hs_own', sell_rate, p))
    w_o = vec(m.own_mass_by_wealth_h[:, 2:end])
    uc_q = [weighted_quantile(uc, w_o, τ) for τ in (0.1, 0.5, 0.9)]
    ltv  = vec(min.(max.(-a_grid, 0.0) ./ (p.q .* hs_own'), 1.0))
    uc_by_ltv = [sum((uc .* w_o)[lo .<= ltv .< hi]) / sum(w_o[lo .<= ltv .< hi])
                 for (lo, hi) in ((0.0, 1e-9), (1e-9, 0.5), (0.5, 1.01))]

    if verbosity > 0
        @printf "Díaz–Luengo-Prado steady state (θ = %.2f, φ_b = %.2f, φ_s = %.2f, r = %.3f, r_m = %.3f)\n" p.θ p.φ_b p.φ_s p.r p.r_m
        @printf "  mass(Λ)              = %.6f\n" sum(res.Λ)
        @printf "  ownership rate       = %.4f\n" m.own_rate
        @printf "  mean wealth / house  = %.4f / %.4f\n" m.mean_wealth m.mean_house
        @printf "  mean mortgage        = %.4f\n" m.mean_mortgage
        @printf "  buy rate (renters)   = %.4f per period\n" buy_rate
        @printf "  sell/resize (owners) = %.4f per period\n" sell_rate
        @printf "  buy threshold, cash on hand by income %s = %s  (down payment + buying cost on h = %.0f: %.2f)\n" p.y_grid round.(threshold; digits = 2) hs[2] down_small
        @printf "  richest populated renter, cash on hand by income = %s  (NaN threshold: no populated renter buys)\n" round.(top_cash; digits = 2)
        @printf "  ownership by income  = %s\n" round.(own_by_y; digits = 3)
        @printf "  ownership by net worth [<0.5, 0.5–1.5, 1.5–3, 3–6, ≥6] = %s\n" round.(own_by_nw; digits = 3)
        @printf "  user cost (share of value), owners p10/p50/p90 = %.4f / %.4f / %.4f\n" uc_q...
        @printf "  user cost by LTV [0, (0,0.5), ≥0.5] = %s\n" round.(uc_by_ltv; digits = 4)
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, own_rate = m.own_rate, buy_rate, sell_rate, threshold, top_cash,
              own_by_nw, own_by_y, uc_q, uc_by_ltv, history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Díaz–Luengo-Prado rent-or-own steady state…")
    @time base = diaz_luengo_prado_steady_state()
    println("\nSame household without transaction costs (φ_b = φ_s = 0):")
    free = diaz_luengo_prado_steady_state(DiazLuengoPradoParams(φ_b = 0.0, φ_s = 0.0))
    @printf "\nOwners' sell/resize rate: %.4f with transaction costs, %.4f without\n" base.sell_rate free.sell_rate
end
