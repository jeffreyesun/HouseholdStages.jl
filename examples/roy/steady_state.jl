###########################################################################
# Roy (1951) — sorting and selection at given skill prices                 #
###########################################################################

# Skill prices are the caller's. At each fishing price the driver solves the block once
# and compares each occupation's workers with the population: their mean log skill in
# their own occupation, and their mean log earnings. With σ_fish > σ_hunt and
# ρ > σ_hunt/σ_fish, fishing is positively selected and hunting negatively.

include("model.jl")

using Printf

"Solve the Roy block at skill prices `π` and read the selection moments."
function roy_steady_state(π, p = roy_params)
    hh  = roy_household(p)
    res = solve_steady_state_given_env!(hh, roy_env(π))
    m   = res.moments
    share_hunt = 1 - m.share_fish
    return (; res.Λ, share_fish = m.share_fish,
              sel_fish = m.logskill_fish_F / m.share_fish - m.logskill_fish,   # fishers vs everyone
              sel_hunt = m.logskill_hunt_H / share_hunt   - m.logskill_hunt,   # hunters vs everyone
              logearn_F = m.logearn_F / m.share_fish, logearn_H = m.logearn_H / share_hunt,
              res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = roy_params
    @printf "Roy: σ_fish = %.2f, σ_hunt = %.2f, ρ = %.2f (ρ > σ_hunt/σ_fish = %.2f)\n" p.σ_fish p.σ_hunt p.ρ p.σ_hunt / p.σ_fish
    println("  π_fish   ΣΛ         share fishing   E[log s_f | F] − E[log s_f]   E[log s_h | H] − E[log s_h]   E[log y | F]   E[log y | H]")
    @time for π_fish in (0.8, 0.9, 1.0, 1.1, 1.2)
        r = roy_steady_state([π_fish, 1.0], p)
        @printf "  %5.2f   %.6f   %13.4f   %27.4f   %27.4f   %12.4f   %12.4f\n" π_fish sum(r.Λ) r.share_fish r.sel_fish r.sel_hunt r.logearn_F r.logearn_H
    end
end
