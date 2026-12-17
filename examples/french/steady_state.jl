##################################################################
# French (2005) — stationary cross-section of older workers       #
##################################################################

# Partial equilibrium at a fixed interest rate: one stationary V/Λ solve over
# all cohorts. The points to verify are French's: participation falls with age,
# those in bad health leave work years earlier, and the earnings test pushes
# exits into the ages 62–64 where it binds — checked against the same economy
# without it.

include("model.jl")

using Printf

"Solve the stationary cross-section and return participation, assets and population by age."
function french_steady_state(p=french_params)
    hh = french_household(p)
    (; Λ, moments) = solve_steady_state_given_env!(hh, french_env(p))
    (; work_by_age, pop_by_age, A_by_age, pop) = moments

    participation           = vec(sum(work_by_age; dims = 2) ./ sum(pop_by_age; dims = 2))
    participation_by_health = work_by_age ./ pop_by_age
    survivors               = vec(sum(pop_by_age; dims = 2))
    assets                  = A_by_age ./ survivors
    return (; participation, participation_by_health, survivors, assets, pop, ΣΛ = sum(Λ))
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = french_params
    println("French (2005) — retirement with health and survival risk")
    @time s = french_steady_state(p)

    ages = calendar_age.(1:p.N, p)
    at(age) = findfirst(==(age), ages)
    drop(age) = s.participation[at(age) - 1] - s.participation[at(age)]

    @printf "  ΣΛ = %.6f (population normalised to one)\n" s.ΣΛ
    @printf "  survivors of a cohort: 51 → 70 → 90 = %.3f → %.3f → %.3f\n" 1.0 s.survivors[at(70)] / s.survivors[1] s.survivors[end] / s.survivors[1]
    println("  participation by age (all / good health / bad health):")
    for age in (51, 55, 58, 60, 61, 62, 63, 64, 65, 66, 68, 70, 71)
        i = at(age)
        @printf "    %d: %.3f / %.3f / %.3f\n" age s.participation[i] s.participation_by_health[i, 1] s.participation_by_health[i, 2]
    end
    s0 = french_steady_state(FrenchParams(ss_withheld = 0.0))
    @printf "  exits at 62 (share of the workforce leaving): %.3f with the earnings test, %.3f without\n" drop(62) / s.participation[at(61)] (s0.participation[at(61)] - s0.participation[at(62)]) / s0.participation[at(61)]
    @printf "  participation at 64: %.3f with the earnings test, %.3f without\n" s.participation[at(64)] s0.participation[at(64)]
    @printf "  median retirement age: good health %d, bad health %d\n" ages[findfirst(<(0.5), s.participation_by_health[:, 1])] ages[findfirst(<(0.5), s.participation_by_health[:, 2])]
    @printf "  mean assets: 51 = %.3f, 62 = %.3f, 70 = %.3f, 85 = %.3f (peak at %d)\n" s.assets[1] s.assets[at(62)] s.assets[at(70)] s.assets[at(85)] ages[argmax(s.assets)]
end
