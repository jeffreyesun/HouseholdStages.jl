##########################################################################
# Artuç, Chaudhuri and McLaren (2010) — steady states and reallocation    #
##########################################################################

# Wages are fixed by the caller. The driver solves the steady state before and after a
# permanent 10% fall in the manufacturing wage, reads gross mobility off one period of
# the forward pass from each sector, and follows the manufacturing employment share along
# the deterministic transition between the two steady states.

include("model.jl")

using Printf

"Solve the ACM block at wages `w`: `V`, the stationary `Λ` and the sector shares."
function acm_steady_state(w, p = acm_params)
    hh  = acm_household(p)
    res = solve_steady_state_given_env!(hh, acm_env(w))
    return (; hh, res.V, res.Λ, res.moments, res.history)
end

"""
The one-period sector transition `P[destination, origin]` at wages `w`, given the steady-state
value `V`: the switching choice's `chosen_sector` over one period of the transition solver from
a unit mass in each origin sector.
"""
function sector_transition(hh, w, V)
    n = length(V)
    P = zeros(n, n)
    for i in 1:n
        Λ_0 = zeros(n); Λ_0[i] = 1.0
        P[:, i] = solve_transition_given_env_path!(hh, [acm_env(w)]; Λ_0, V_T = V).moments_path[1].chosen_sector
    end
    return P
end

"""
The deterministic transition after the wage shock: start from the pre-shock distribution,
face post-shock wages for `T` periods, end at the post-shock value.
"""
function acm_transition(p = acm_params; T = 60)
    before = acm_steady_state(p.w, p)
    after  = acm_steady_state(p.w_shock, p)
    path   = solve_transition_given_env_path!(after.hh, fill(acm_env(p.w_shock), T);
                                              Λ_0 = before.Λ, V_T = after.V)
    L_mfg  = [m.L_mfg for m in path.moments_path]
    return (; before, after, L_mfg)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = acm_params
    @time (; before, after, L_mfg) = acm_transition(p)

    m0 = before.moments
    P  = sector_transition(before.hh, p.w, before.V)
    gross = sum(before.Λ[i] * (1 - P[i, i]) for i in eachindex(before.Λ))
    println("ACM steady state at equal wages $(p.w):")
    @printf "  ΣΛ                  = %.6f\n" sum(before.Λ)
    @printf "  shares ag/mfg/svc   = %.4f / %.4f / %.4f\n" m0.L_ag m0.L_mfg m0.L_svc
    @printf "  gross switching     = %.4f per year (net flow 0)\n" gross

    m1 = after.moments
    println("\nAfter a permanent 10% fall in the manufacturing wage $(p.w_shock):")
    @printf "  ΣΛ                  = %.6f\n" sum(after.Λ)
    @printf "  shares ag/mfg/svc   = %.4f / %.4f / %.4f\n" m1.L_ag m1.L_mfg m1.L_svc
    @printf "  lifetime loss U[svc] − U[mfg] = %.4f (%.4f if it could never leave)\n" after.V[3] - after.V[2] 0.1 / (1 - p.β)

    gap  = L_mfg .- m1.L_mfg
    half = findfirst(g -> abs(g) <= abs(gap[1]) / 2, gap) - 1
    println("\nManufacturing share along the transition:")
    for t in (0, 1, 2, 5, 10, 20, 40)
        @printf "  year %2d: %.4f\n" t L_mfg[t + 1]
    end
    @printf "  half-life of the adjustment = %d years\n" half
end
