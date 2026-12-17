###########################################################################
# Dix-Carneiro (2014) — steady states and a trade liberalisation           #
###########################################################################

# Wages are fixed by the caller. The driver solves the steady state before and after a
# permanent 5% fall in the tradables wage, reads a tradables worker's chance of staying in
# the sector by its tradables experience (one period of the transition solver from a unit
# mass), follows tradables employment along the transition, and repeats the liberalisation
# with experience capped at 10 years to show what the cap does to the half-life.

include("model.jl")

using Printf

"Solve the Dix-Carneiro block at base wages `w`."
function dix_carneiro_steady_state(w, p = dix_carneiro_params)
    hh  = dix_carneiro_household(p)
    res = solve_steady_state_given_env!(hh, dix_carneiro_env(w))
    return (; hh, res.V, res.Λ, res.moments, res.history)
end

"""
The probability that a worker of the median comparative advantage who spent last year in
tradables, with `k` years of tradables experience and none in non-tradables, works in tradables
this year, at wages `w` and value `V`.
"""
function stay_in_T(ss, w, k, p = dix_carneiro_params)
    median_θ = (length(p.θ) + 1) ÷ 2
    Λ_0 = zeros(size(ss.Λ)); Λ_0[median_θ, k + 1, 1, 2, 1] = 1.0
    path = solve_transition_given_env_path!(ss.hh, [dix_carneiro_env(w)]; Λ_0, V_T = ss.V)
    return path.moments_path[1].L_T
end

"Tradables employment along the transition from the pre- to the post-liberalisation steady state."
function liberalisation(before, after, p = dix_carneiro_params; T = 60)
    path = solve_transition_given_env_path!(after.hh, fill(dix_carneiro_env(p.w_shock), T);
                                            Λ_0 = before.Λ, V_T = after.V)
    return [m.L_T for m in path.moments_path]
end

"The first year in which the tradables share has closed half its gap to the new steady state."
half_life(before, after, L_T) =
    findfirst(L -> abs(L - after.moments.L_T) <= abs(before.moments.L_T - after.moments.L_T) / 2, L_T)

"Both steady states, the tradables path between them and its half-life, at parameters `p`."
function solve_liberalisation(p = dix_carneiro_params)
    before = dix_carneiro_steady_state(p.w, p)
    after  = dix_carneiro_steady_state(p.w_shock, p)
    L_T    = liberalisation(before, after, p)
    return (; before, after, L_T, half = half_life(before, after, L_T))
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = dix_carneiro_params
    capped = DixCarneiroParams(N_exp = 11)          # experience capped at 10, below the profile's peak
    @time (; before, after, L_T, half) = solve_liberalisation(p)
    @time short = solve_liberalisation(capped)

    for (label, ss) in (("before", before), ("after", after))
        m = ss.moments
        @printf "%-6s: ΣΛ = %.6f   home/T/N = %.4f / %.4f / %.4f   mean own experience T = %.2f, N = %.2f\n" label sum(ss.Λ) m.L_home m.L_T m.L_N m.exp_in_T / m.L_T m.exp_in_N / m.L_N
    end
    sector_exp_mass = before.moments.sector_exp_mass
    @printf "share of tradables workers at the experience cap of %d: %.4f\n" p.N_exp - 1 sector_exp_mass[2, end] / sum(sector_exp_mass[2, :])

    println("\nChance a median tradables worker stays in tradables, by years of tradables experience:")
    println("  years    before    after")
    for k in (0, 1, 3, 5, 10, 20)
        @printf "  %5d    %.4f    %.4f\n" k stay_in_T(before, p.w, k, p) stay_in_T(after, p.w_shock, k, p)
    end

    println("\nTradables employment after the liberalisation:")
    for t in (1, 2, 5, 10, 20, 40)
        @printf "  year %2d: %.4f\n" t L_T[t]
    end
    @printf "  fall = %.1f%%, half-life = %d years\n" 100 * (after.moments.L_T / before.moments.L_T - 1) half

    @printf "\nWith experience capped at 10: T share %.4f -> %.4f (%.1f%%), half-life = %d years\n" short.before.moments.L_T short.after.moments.L_T 100 * (short.after.moments.L_T / short.before.moments.L_T - 1) short.half
end
