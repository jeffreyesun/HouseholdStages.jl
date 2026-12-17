##################################################################
# Rust–Phelan (1997) — stationary cross-section, claiming hazard  #
##################################################################

# One stationary V/Λ solve over all cohorts; there are no prices. The point to
# verify is Rust and Phelan's: the retirement hazard spikes at 65, after which
# delaying the claim is paid at an actuarially unfair 3% a year. It is checked
# against the same economy with an 8% credit after 65, close to fair.

include("model.jl")

using Printf

"Solve the stationary cross-section and return the retirement hazard and participation by age."
function rp_steady_state(p=rp_params)
    hh = rp_household(p)
    (; Λ, moments) = solve_steady_state_given_env!(hh, (;))
    (; pop_by_status, work_by_health, pop_by_health) = moments

    claim_ages = p.early_age:p.late_age
    a_of(A)    = A - p.age0 + 1
    claims     = [pop_by_status[a_of(A), A - p.early_age + 2] for A in claim_ages]
    workers    = [pop_by_status[a_of(A), 1] for A in claim_ages]
    hazard     = claims ./ (claims .+ workers)
    participation_by_health = work_by_health ./ pop_by_health
    return (; claim_ages, hazard, participation_by_health, ΣΛ = sum(Λ))
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = rp_params
    println("Rust–Phelan (1997) — retirement and Social Security claiming")
    @time s = rp_steady_state(p)
    fair = rp_steady_state(RPParams(credit = 0.08))

    @printf "  ΣΛ = %.6f\n" s.ΣΛ
    println("  retirement hazard by age (3% credit after 65 / 8% credit):")
    for (A, h, hf) in zip(s.claim_ages, s.hazard, fair.hazard)
        @printf "    %d: %.3f / %.3f\n" A h hf
    end
    @printf "  hazard 65 / hazard 64: %.2f with the 3%% credit, %.2f with the 8%% credit\n" s.hazard[4] / s.hazard[3] fair.hazard[4] / fair.hazard[3]
    i60, i64 = 60 - p.age0 + 1, 64 - p.age0 + 1
    @printf "  participation at 60 / 64: good health %.3f / %.3f, bad health %.3f / %.3f\n" s.participation_by_health[i60, 1] s.participation_by_health[i64, 1] s.participation_by_health[i60, 2] s.participation_by_health[i64, 2]
end
