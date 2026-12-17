##################################################################
# Caballero–Engel (1999) — the adjustment hazard                  #
##################################################################

# One stationary V/Λ solve over firms at the fixed discount factor. The gap of
# a firm is the log of its target — the capital adjusters with its productivity
# choose — less the log of its depreciated stock. The point to verify is
# Caballero and Engel's: the adjustment hazard rises with the absolute gap,
# smoothly rather than jumping from zero to one as in an (S,s) rule.

include("model.jl")

using Printf

"Solve the stationary distribution and return the adjustment frequency and the hazard by gap."
function ce_steady_state(p=ce_params; edges=[-Inf, -0.4, -0.2, -0.05, 0.05, 0.2, 0.4, 0.6, 0.8, Inf])
    (; Λ, moments) = solve_steady_state_given_env!(ce_firm(p), (;))
    (; adjusters, firms, log_target, adjusters_z, mean_k) = moments

    gap  = (log_target ./ adjusters_z)' .- log.(k_grid(p))      # (k, z)
    bins = [findall(x -> lo <= x < hi, gap) for (lo, hi) in zip(edges[1:end-1], edges[2:end])]
    hazard = [sum(firms[b]) > 1e-8 ? sum(adjusters[b]) / sum(firms[b]) : NaN for b in bins]
    share  = [sum(firms[b]) for b in bins]
    return (; frequency = sum(adjusters) / sum(firms), edges, hazard, share, mean_k, ΣΛ = sum(Λ))
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = ce_params
    println("Caballero–Engel (1999) — generalized (S,s) investment")
    @time s = ce_steady_state(p)
    @printf "  ΣΛ = %.6f, mean k = %.3f\n" s.ΣΛ s.mean_k
    @printf "  adjustment frequency = %.3f a period\n" s.frequency
    println("  hazard by gap  log(target) − log(k):")
    for (i, (h, m)) in enumerate(zip(s.hazard, s.share))
        @printf "    [%5.2f, %5.2f): hazard %.3f  (share of firms %.3f)\n" s.edges[i] s.edges[i+1] h m
    end
end
