##########################################################################
# Dotsey, King and Wolman (1999) — steady state                           #
##########################################################################
#
# Partial equilibrium at a fixed inflation rate: one stationary V/Λ solve over (price, z). The
# property checked is the paper's state-dependent hazard: the probability of resetting rises as
# inflation erodes the relative price further below its target. Under inflation the target sits
# above the static optimum, so the hazard is lowest at a positive gap.

include("model.jl")

using Printf

"""
The reset hazard binned by the price gap `log p − log p*(z)` of the firms facing the choice: in each
bin, the mass resetting over the mass choosing, read off the logit leaf's two moments.
"""
function hazard_by_gap(m, p = dkw_params; edges = -0.24:0.06:0.24)
    z_grid, _ = marginal_cost(p)
    gap = log.(price_grid(p)) .- log.(p_star.(z_grid', p))
    resetting, choosing = vec(m.resetting), vec(m.choosing)
    bins = collect(zip(edges[1:end-1], edges[2:end]))
    mass   = [sum(choosing[vec(lo .<= gap .< hi)]) for (lo, hi) in bins]
    hazard = [mass[i] > 1e-8 ? sum(resetting[vec(lo .<= gap .< hi)]) / mass[i] : NaN
              for (i, (lo, hi)) in enumerate(bins)]
    return (; bins, hazard, mass)
end

"""
Solve the Dotsey–King–Wolman firm block and report mass, the mean markup, the frequency of price
change and the hazard by price gap.
"""
function dkw_steady_state(p = dkw_params; verbosity = 1)
    firm = dkw_firm(p)
    res  = solve_steady_state_given_env!(firm, (; p.r, p.π))
    m    = res.moments
    freq = sum(m.resetting) / sum(m.choosing)
    h    = hazard_by_gap(m, p)
    occupied = filter(i -> h.mass[i] > 1e-3, eachindex(h.hazard))
    lowest   = occupied[argmin(h.hazard[occupied])]             # the bin holding the reset target
    falling  = issorted(h.hazard[filter(<=(lowest), occupied)]; rev = true)

    if verbosity > 0
        @printf "Dotsey–King–Wolman random menu costs (ε = %.1f, F = %.4f, ξ = %.4f, π = %.3f, r = %.3f)\n" p.ε p.F p.ξ p.π p.r
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
        @printf "  V finite everywhere       = %s\n" all(isfinite, res.V)
        @printf "  ΣΛ                        = %.8f\n" sum(res.Λ)
        @printf "  mean relative price       = %.4f\n" m.mean_price
        @printf "  mean posted price         = %.4f\n" m.mean_posted_price
        @printf "  mean markup (p̄ / z̄)       = %.4f  (static %.4f)\n" m.mean_price / m.mean_z p.ε / (p.ε - 1)
        @printf "  mean profit               = %.4f\n" m.mean_profit
        @printf "  frequency of price change = %.4f\n" freq
        println("  reset hazard by gap log p − log p* (mass facing the choice in brackets):")
        for (i, (lo, hi)) in enumerate(h.bins)
            @printf "    [%+.2f, %+.2f): %s  [%.3f]\n" lo hi (isnan(h.hazard[i]) ? "   —  " : @sprintf("%.4f", h.hazard[i])) h.mass[i]
        end
        @printf "  lowest hazard at gap [%+.2f, %+.2f): resets land above the static optimum\n" h.bins[lowest]...
        @printf "  hazard rises as the price erodes below it = %s\n" falling
    end
    return (; V = res.V, Λ = res.Λ, m, freq, h, falling)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Dotsey–King–Wolman steady state…")
    @time res = dkw_steady_state()
    @assert abs(sum(res.Λ) - 1) < 1e-6 "stationary mass leaked"
    @assert res.falling "the reset hazard does not rise as the price erodes"
end
