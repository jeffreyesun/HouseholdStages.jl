############################################################
# Ben-Porath life cycle — finite-horizon backward + forward #
############################################################

# Partial equilibrium (the rental rate `R` is exogenous), so there is no market
# to clear. The "outer loop" is the life-cycle solve itself: the library's
# `solve_transition_given_env_path!` runs a finite-horizon backward induction over
# the single investment-composition household block and then a forward cohort
# sweep, and reports the block's `at_start` moment `mean_h_start` each age. The
# age-specific ability profile is threaded through `env` here, never inside a
# household stage. See `model.jl` for the one-stage block.
#
# The transition path runs from a zero terminal continuation over ages N_age … 1,
# seating each age's policy `h ↦ h'(h)` at its env `(; R, a = ability_at_age(t))`;
# its forward sweep pushes a cohort born at `h0` (a point mass) through those
# policies. The age-t marginal is the human-capital distribution of the age-t
# cross-section, and the profile over ALL ages is the hump-shaped life-cycle
# human-capital profile — the non-degenerate cross-section the model exists to
# produce.

include("model.jl")

using Printf

"""
Solve the Ben-Porath life cycle by finite-horizon backward induction + forward
cohort simulation at the exogenous rental rate `R`. Returns the age profile of
mean human capital (`mean_h_by_age`), the lifetime cross-section `Λ_panel`
(`N_h × N_age`, one column per age, each column a unit-mass age marginal), the
per-age value arrays `V_by_age`, and the lifetime moments.
"""
function human_capital_life_cycle(p = human_capital_params; verbosity = 1)
    hh     = human_capital_household(p)
    h_axis = GriddedContinuous(p.h_min, p.h_max, p.N_h)
    h_grid = collect(Float64, axisvalues(h_axis))

    env_at(t) = (; R = p.R, a = ability_at_age(t, p))

    # Finite-horizon solve: backward induction down the age-indexed env path from
    # a zero terminal continuation, then the forward push of the newborn cohort.
    # `Λ_path[t]` is the age-t marginal and `V_path[t]` the value at the START of
    # age t; `moments_path[t].mean_h_start` is its mean human capital.
    i0       = argmin(abs.(h_grid .- p.h0))
    Λ_0      = zeros(p.N_h); Λ_0[i0] = 1.0
    tr       = solve_transition_given_env_path!(hh, [env_at(t) for t in 1:p.N_age];
                                                Λ_0, V_T = zeros(p.N_h))
    V_by_age = tr.V_path[1:p.N_age]
    Λ_panel  = reduce(hcat, tr.Λ_path[1:p.N_age])

    mean_h_by_age  = [m.mean_h_start for m in tr.moments_path]
    lifetime_mean_h = sum(mean_h_by_age) / p.N_age
    earnings_by_age = p.R .* mean_h_by_age
    peak_age        = argmax(mean_h_by_age)

    if verbosity > 0
        @printf "Ben-Porath life cycle (N_age = %d, γ = %.2f, δ = %.2f, R = %.2f)\n" p.N_age p.γ p.δ p.R
        @printf "  cohort mass (every age) = %.6f … %.6f\n" minimum(sum(Λ_panel; dims = 1)) maximum(sum(Λ_panel; dims = 1))
        @printf "  V finite everywhere     = %s\n" all(all.(isfinite, V_by_age))
        @printf "  h at birth  (age 1)     = %.3f\n" mean_h_by_age[1]
        @printf "  h at peak   (age %2d)    = %.3f\n" peak_age mean_h_by_age[peak_age]
        @printf "  h at last   (age %2d)    = %.3f\n" p.N_age mean_h_by_age[end]
        @printf "  lifetime mean h         = %.3f\n" lifetime_mean_h
        @printf "  lifetime mean earnings  = %.3f\n" sum(earnings_by_age) / p.N_age
    end
    return (; mean_h_by_age, earnings_by_age, lifetime_mean_h, peak_age,
              Λ_panel, V_by_age, h_grid)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving Ben-Porath human-capital life cycle…")
    @time human_capital_life_cycle()
end
