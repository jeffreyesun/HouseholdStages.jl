##########################################################################
# Caballero, Engel and Haltiwanger (1997) — steady state                  #
##########################################################################
#
# Partial equilibrium: one stationary V/Λ solve over (n, z). The property checked is the one the
# paper is known for: the probability of adjusting rises with the size of the employment gap
# `log n − log n*(z)`, so the hazard is low near the target and high far from it.

include("model.jl")

using Printf

"""
The adjustment hazard binned by the absolute employment gap: for each bin of `|log n − log n*(z)|`,
the mass adjusting over the mass facing the choice, read off the logit leaf's two moments.
"""
function hazard_by_gap(m, p = ceh_params; edges = 0.0:0.2:1.2)
    z_grid, _ = productivity(p)
    gap = abs.(log.(employment_grid(p)) .- log.(n_star.(z_grid', p)))      # (n, z)
    adjusting, choosing = vec(m.adjusting), vec(m.choosing)
    bins = [(lo, hi) for (lo, hi) in zip(edges[1:end-1], edges[2:end])]
    hazard = map(bins) do (lo, hi)
        in_bin = vec(lo .<= gap .< hi)
        mass   = sum(choosing[in_bin])
        mass > 1e-8 ? sum(adjusting[in_bin]) / mass : NaN
    end
    mass = [sum(choosing[vec(lo .<= gap .< hi)]) for (lo, hi) in bins]
    return (; bins, hazard, mass)
end

"""
Solve the adjustment-hazard firm block and report mass, mean employment and profit, the aggregate
adjustment frequency and the hazard by gap size.
"""
function ceh_steady_state(p = ceh_params; verbosity = 1)
    firm = ceh_firm(p)
    res  = solve_steady_state_given_env!(firm, (; p.r))
    m    = res.moments
    freq = sum(m.adjusting) / sum(m.choosing)
    h    = hazard_by_gap(m, p)
    occupied = filter(i -> h.mass[i] > 1e-4, eachindex(h.hazard))
    rising   = issorted(h.hazard[occupied])

    if verbosity > 0
        @printf "Caballero–Engel–Haltiwanger hazards (θ = %.2f, w = %.2f, F = %.2f, ε = %.3f, r = %.3f)\n" p.θ p.w p.F p.ε p.r
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
        @printf "  V finite everywhere  = %s\n" all(isfinite, res.V)
        @printf "  ΣΛ                   = %.8f\n" sum(res.Λ)
        @printf "  mean n               = %.4f\n" m.mean_n
        @printf "  mean profit          = %.4f\n" m.mean_profit
        @printf "  adjustment frequency = %.4f\n" freq
        println("  hazard by |gap| (mass facing the choice in brackets):")
        for (i, (lo, hi)) in enumerate(h.bins)
            @printf "    |gap| ∈ [%.1f, %.1f): %s  [%.3f]\n" lo hi (isnan(h.hazard[i]) ? "   —  " : @sprintf("%.4f", h.hazard[i])) h.mass[i]
        end
        @printf "  hazard rises with |gap| = %s\n" rising
    end
    return (; V = res.V, Λ = res.Λ, m, freq, h, rising)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Caballero–Engel–Haltiwanger adjustment-hazard steady state…")
    @time res = ceh_steady_state()
    @assert abs(sum(res.Λ) - 1) < 1e-6 "stationary mass leaked"
    @assert res.rising "the adjustment hazard does not rise with the gap"
end
