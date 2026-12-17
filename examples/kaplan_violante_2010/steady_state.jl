##################################################################
# Kaplan–Violante (2010) — insurance coefficients                 #
##################################################################

# Partial equilibrium at a fixed interest rate: one stationary V/Λ solve over
# all cohorts. The insurance coefficient of a shock x is φ_x = 1 − cov(Δlog c, x)
# / var(x). This period's η and ε are independent of everything a household
# brings into the period, so with three symmetric points the covariance ratio is
# the gap in mean log consumption between the high and low draw over twice the
# shock's size. KV's finding to check: transitory shocks are mostly insured,
# permanent ones mostly not, and insurance of permanent shocks rises with age.

include("model.jl")

using Printf

"Insurance coefficient from mean log consumption at the low and high draw of a shock of size `h`."
insurance(E_lo, E_hi, h) = 1 - (E_hi - E_lo) / 2h

"Solve the stationary cross-section and return the insurance coefficients and the wealth profile."
function kv_steady_state(p=kv_params)
    hh = kv_household(p)
    (; Λ, moments) = solve_steady_state_given_env!(hh, kv_env(p))
    (; logc, mass, A, A_by_age) = moments

    # Mean log consumption at each draw over a set of ages
    E_η(ages) = [sum(logc[k, :, ages]) / sum(mass[k, :, ages]) for k in 1:3]
    E_ε(ages) = [sum(logc[:, k, ages]) / sum(mass[:, k, ages]) for k in 1:3]
    φ_η(ages) = insurance(E_η(ages)[1], E_η(ages)[3], z_step(p))
    φ_ε(ages) = insurance(E_ε(ages)[1], E_ε(ages)[3], ε_grid(p)[3])

    working = 1:p.N_work
    return (; φ_η = φ_η(working), φ_ε = φ_ε(working),
              φ_η_young = φ_η(1:10), φ_η_old = φ_η(p.N_work-9:p.N_work),
              A, assets = p.N .* A_by_age, ΣΛ = sum(Λ))
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = kv_params
    println("Kaplan–Violante (2010) — life-cycle consumption insurance")
    @time s = kv_steady_state(p)
    peak = argmax(s.assets)
    @printf "  ΣΛ = %.6f, mean wealth = %.3f\n" s.ΣΛ s.A
    @printf "  assets by age: 25 = %.3f, 45 = %.3f, peak %.3f at %d (retire after %d), 84 = %.3f\n" s.assets[1] s.assets[21] s.assets[peak] 24 + peak 24 + p.N_work s.assets[end]
    @printf "  insurance of transitory shocks φ_ε = %.3f\n" s.φ_ε
    @printf "  insurance of permanent shocks  φ_η = %.3f (ages 25–34: %.3f, ages 50–59: %.3f)\n" s.φ_η s.φ_η_young s.φ_η_old
end
