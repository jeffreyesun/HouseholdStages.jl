###########################################################################
# Lee and Wolpin (2006) — stationary cohorts and mobility by age           #
###########################################################################

# Wages are fixed. One inner solve gives the stationary population of overlapping
# cohorts. Mobility and earnings by age are read by running one period of the
# transition solver from the part of that population of each age (and, for mobility,
# each sector of origin) and reading the moments the sector choice emits.

include("model.jl")

using Printf

"Solve the Lee–Wolpin block at base wages `w`."
function lee_wolpin_steady_state(p = lee_wolpin_params, w = p.w)
    hh  = lee_wolpin_household(p)
    res = solve_steady_state_given_env!(hh, lee_wolpin_env(w))
    return (; hh, res.V, res.Λ, res.moments, res.history)
end

"The stationary population restricted to `age` and, if given, to origin `sector` index `s`."
function cohort(Λ, age; s = :)
    Λ_0 = zeros(size(Λ))
    Λ_0[:, :, s, age] .= Λ[:, :, s, age]
    return Λ_0
end

"The moments the sector choice emits for the population `Λ_0`, over one period."
one_period(ss, Λ_0, w) =
    solve_transition_given_env_path!(ss.hh, [lee_wolpin_env(w)]; Λ_0, V_T = ss.V).moments_path[1]

"""
By age: the share of last period's goods and services workers who move to the other sector,
the employment rate, and mean earnings of the employed. Age 1 has no previous sector. The
employment and earnings are the sector choice's by-age moments; the mobility numerator is the
one-period transition of each origin sector's age-`a` population, and its denominator the mass
that population brings to the choice.
"""
function by_age(ss, w, p = lee_wolpin_params)
    m = ss.moments
    map(2:p.N_age) do a
        from_G = one_period(ss, cohort(ss.Λ, a; s = 2), w)
        from_S = one_period(ss, cohort(ss.Λ, a; s = 3), w)
        moved = from_G.L_S + from_S.L_G
        employed = m.age_G[a] + m.age_S[a]
        (; age = a, mobility = moved / (from_G.age_mass[a] + from_S.age_mass[a]),
           employment = employed / m.age_mass[a], earnings = m.age_earnings[a] / employed)
    end
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = lee_wolpin_params
    @time begin
        ss   = lee_wolpin_steady_state(p)
        prof = by_age(ss, p.w, p)
    end
    m = ss.moments
    println("Lee–Wolpin stationary cohorts:")
    @printf "  ΣΛ                 = %.6f\n" sum(ss.Λ)
    @printf "  home / goods / services = %.4f / %.4f / %.4f\n" m.L_home m.L_G m.L_S
    println("\n  age   mobility   employment   mean earnings")
    for r in prof
        @printf "  %3d   %8.4f   %10.4f   %13.4f\n" r.age r.mobility r.employment r.earnings
    end
end
