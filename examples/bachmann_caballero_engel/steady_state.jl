##################################################################
# Bachmann–Caballero–Engel (2013) — maintenance and the hazard     #
##################################################################

# One stationary V/Λ solve over firms at the fixed discount factor, with and
# without maintenance investment. The gap of a firm is the log of its target —
# the capital adjusters with its productivity choose — less the log of its
# stock after decay. The points to verify are BCE's: adjustment is lumpy with a
# hazard rising in the gap, and maintenance, a steady share of investment that
# needs no fixed cost, slows the drift away from target, so firms adjust less
# often and a smaller share of investment comes in lumps.

include("model.jl")

using Printf

"Solve the stationary distribution and return the adjustment frequency, investment split and hazard by gap."
function bce_steady_state(p=bce_params; edges=[-Inf, -0.2, 0.0, 0.1, 0.2, 0.3, 0.4, Inf])
    (; Λ, moments) = solve_steady_state_given_env!(bce_firm(p), (;))
    (; adjusters, firms, lumpy, maintenance, log_target, adjusters_z, mean_k) = moments

    gap  = (log_target ./ adjusters_z)' .- log.(k_grid(p))      # (k, z)
    bins = [findall(x -> lo <= x < hi, gap) for (lo, hi) in zip(edges[1:end-1], edges[2:end])]
    hazard = [sum(firms[b]) > 1e-8 ? sum(adjusters[b]) / sum(firms[b]) : NaN for b in bins]
    return (; frequency = sum(adjusters), maintenance_share = maintenance / (maintenance + lumpy),
              investment_rate = (maintenance + lumpy) / mean_k, edges, hazard, mean_k, ΣΛ = sum(Λ),
              edge_mass = sum(firms[1:3, :]) + sum(firms[end-2:end, :]))
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = bce_params
    println("Bachmann–Caballero–Engel (2013) — lumpy investment with maintenance")
    @time s = bce_steady_state(p)
    s0 = bce_steady_state(BCEParams(χ = 0.0))
    @printf "  ΣΛ = %.6f\n" s.ΣΛ
    @printf "  capital grid [%.2f, %.1f], %d nodes, shared by both economies\n" first(k_grid(p)) last(k_grid(p)) p.N_k
    for (name, x) in ((@sprintf("maintenance χ = %.3f", p.χ), s), ("no maintenance", s0))
        @printf "  %-22s adjustment frequency %.3f, investment rate %.3f, maintenance share %.3f, mean k %.2f, mass in the 3 lowest and 3 highest k nodes %.1e\n" name x.frequency x.investment_rate x.maintenance_share x.mean_k x.edge_mass
    end
    @printf "  hazard by gap  log(target) − log(k)  (χ = %.3f / χ = 0):\n" p.χ
    for i in eachindex(s.hazard)
        @printf "    [%5.2f, %5.2f): %.3f / %.3f\n" s.edges[i] s.edges[i+1] s.hazard[i] s0.hazard[i]
    end
end
