######################################################################
# Manuelli–Seshadri — finite-horizon backward + forward cohort        #
######################################################################

# Partial equilibrium (the wage is exogenous), so there is no market to clear. The
# solve is the life-cycle solve itself, run by the exported transition-path solver
# `solve_transition_given_env_path!` along the age-indexed env path: a finite-horizon
# backward induction over the single `ArgmaxStage(:h) ∘ TimeDiscountingStage` block,
# then a forward cohort sweep. The schooling→work phase switch is threaded through
# `env` here via `env_at_age`, never inside a household stage. This is the
# `examples/human_capital` driver with a phase-dependent env; the schooling corner is
# env, not a new stage.

include("model.jl")

using Printf

"""
Solve the Manuelli–Seshadri multi-stage human-capital life cycle with the exported
transition-path solver along the age-indexed env path: finite-horizon backward
induction from the zero terminal continuation, then a forward cohort from a unit
point mass born at h0. Returns the age profile of mean human capital
(`mean_h_by_age`, the block's `at_start` moment at each age), the gross-investment and
earnings profiles, the phase boundary, the lifetime cross-section `Λ_panel`
(`N_h × N_age`), the per-age value arrays `V_by_age`, and the human-capital grid.
"""
function manuelli_seshadri_life_cycle(p = manuelli_seshadri_params; verbosity = 1)
    hh     = manuelli_seshadri_household(p)
    h_grid = collect(Float64, axis_grid(start_layout(hh), :h))

    env_path = [env_at_age(t, p) for t in 1:p.N_age]

    # Backward from zero continuation past the last age; one unit point mass born at h0.
    i0  = argmin(abs.(h_grid .- p.h0))
    Λ_0 = zeros(p.N_h); Λ_0[i0] = 1.0
    res = solve_transition_given_env_path!(hh, env_path; Λ_0, V_T = zeros(p.N_h))
    (; V_path, Λ_path, moments_path) = res

    V_by_age      = V_path[1:p.N_age]                       # value at the start of each age
    Λ_panel       = reduce(hcat, Λ_path[1:p.N_age])         # cross-section at the start of each age
    mean_h_by_age = [m.mean_h for m in moments_path]
    earn_by_age   = [m.mean_earnings for m in moments_path]
    # Gross investment implied by the realized h-path: i_t = h_{t+1} − (1−δ)h_t.
    invest_by_age   = [t < p.N_age ? max(mean_h_by_age[t + 1] - (1 - p.δ) * mean_h_by_age[t], 0.0) : 0.0
                       for t in 1:p.N_age]
    peak_age        = argmax(mean_h_by_age)

    if verbosity > 0
        @printf "Manuelli–Seshadri multi-stage HC (N_age = %d, T_school = %d, γ = %.2f, δ = %.2f)\n" p.N_age p.T_school p.γ p.δ
        @printf "  cohort mass (every age)      = %.6f … %.6f\n" minimum(sum(Λ_panel; dims = 1)) maximum(sum(Λ_panel; dims = 1))
        @printf "  V finite everywhere          = %s\n" all(all.(isfinite, V_by_age))
        @printf "  h at birth   (age  1)        = %.3f\n" mean_h_by_age[1]
        @printf "  h at end of school (age %2d)  = %.3f\n" p.T_school mean_h_by_age[p.T_school]
        @printf "  h at peak    (age %2d)        = %.3f\n" peak_age mean_h_by_age[peak_age]
        @printf "  h at last    (age %2d)        = %.3f\n" p.N_age mean_h_by_age[end]
        @printf "  schooling-phase HC growth    = %.1f%% per age\n" 100 * ((mean_h_by_age[p.T_school] / mean_h_by_age[1])^(1 / max(p.T_school - 1, 1)) - 1)
        @printf "  mean investment: school/work = %.3f / %.3f\n" (sum(invest_by_age[1:p.T_school]) / p.T_school) (sum(invest_by_age[p.T_school+1:end]) / (p.N_age - p.T_school))
    end
    return (; mean_h_by_age, earn_by_age, invest_by_age, peak_age,
              T_school = p.T_school, Λ_panel, V_by_age, h_grid)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving Manuelli–Seshadri multi-stage human-capital life cycle…")
    @time manuelli_seshadri_life_cycle()
end
