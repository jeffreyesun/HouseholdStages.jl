####################################################################
# Longevity-effort life cycle — age as a state, stationary solve    #
####################################################################

# Partial equilibrium (the return `r` and income `y` are exogenous), so there is
# no market to clear. The household block carries age as a state:
# `AdvanceAgeStage` ages every household and `EntryStage` injects the newborn
# cohort, so the block's stationary `V`/`Λ` solve IS the finite-horizon life
# cycle — `V` the backward induction from the death of the oldest cohort, `Λ` the
# cohort cross-section. See `model.jl` for the block.
#
# The survival `RetentionStage`'s backward sets `V_alive_start = c*(V_alive_after)`
# (death value = 0), so the seated survival weight
# `θ*(w) = clamp(κ·V_alive_after(w), 0, 1)` rises with the continuation value of
# being alive — richer / younger agents (more value to protect) buy more survival.
# Each age the survival draw moves a `1−θ(w)` share of the alive mass into the
# absorbing dead state, so the alive sub-mass traces the chosen survival curve.
# Total grid mass is conserved (it accumulates in `dead`).

include("model.jl")

using Printf

"""
Solve the longevity-effort life cycle with the exported stationary solver at the
exogenous env `(; r, y)`: the block's `V` is the finite-horizon backward induction
and its `Λ` the cohort cross-section. Returns the age profiles of the survival
rate (`survival_by_age`), mean wealth among the living (`mean_wealth_by_age`),
mean consumption among survivors (`mean_cons_by_age`), the survival-effort policy
panel `θ_panel` (`N_w × N_age`, alive slice), the lifetime cross-section panel
`Λ_panel` (`N_w × 2 × N_age`), the per-age value arrays `V_by_age`, and life
expectancy `Σ_t survival`.
"""
function longevity_life_cycle(p = longevity_params; verbosity = 1)
    hh      = longevity_household(p)
    w_axis  = GriddedContinuous(p.w_min, p.w_max, p.N_w; spacing = :log)
    w_grid  = collect(Float64, axisvalues(w_axis))
    env     = longevity_env(p)

    # Newborn cohort: a unit point mass born ALIVE at the grid point nearest w0.
    # The block ages it through the life cycle; V carries the finite-horizon
    # backward induction and Λ the cohort cross-section.
    i0 = argmin(abs.(w_grid .- p.w0))
    Λ_init = zeros(p.N_w, 2, p.N_age); Λ_init[i0, 1, 1] = 1.0   # newborn: alive, wealth ≈ w0

    res = solve_steady_state_given_env!(hh, env; Λ_init)

    V_by_age = [res.V[:, :, t] for t in 1:p.N_age]              # value at the START of each age
    Λ_panel  = res.Λ                                            # (N_w, 2, N_age): the cohort cross-section
    θ_panel  = res.policies.θ[:, 1, :]                          # Survival (RetentionStage) policy, alive slice
    m = res.moments
    cons_alive = m.C_alive                                      # ∫ c·1{alive} dΛ at the savings choice
    living_in  = m.alive_mass_in                                # alive mass entering savings (survivors)
    living_out = m.living_mass                                  # alive mass leaving the period
    wealth_out = m.wealth_living                                # ∫ w·1{alive} dΛ leaving the period

    alive_mass         = [1.0; living_out[1:end-1]]                     # mass alive at start of each age
    survival_by_age    = alive_mass                                     # cohort starts at mass 1
    wealth_mass_alive  = [w_grid[i0]; wealth_out[1:end-1]]              # ∫ w dΛ over the alive slice
    mean_wealth_by_age = wealth_mass_alive ./ max.(alive_mass, eps())   # per-capita among the living
    life_expectancy    = sum(alive_mass)                                # Σ_t survival = expected lifespan

    mean_cons_by_age = map((C, M) -> M > eps() ? C / M : 0.0, cons_alive, living_in)  # per-capita among survivors

    if verbosity > 0
        total_mass = vec(sum(Λ_panel; dims = (1, 2)))
        @printf "Longevity-effort life cycle (N_age = %d, σ = %.1f, κ = %.3f, b̄ = %.2f, r = %.3f)\n" p.N_age p.σ p.cost_curvature p.flow_alive p.r
        @printf "  total grid mass (every age) = %.6f … %.6f (conserved, alive+dead)\n" minimum(total_mass) maximum(total_mass)
        @printf "  V finite everywhere         = %s\n" all(all.(isfinite, V_by_age))
        @printf "  survival: age 1 / mid / end = %.4f / %.4f / %.4f\n" survival_by_age[1] survival_by_age[cld(p.N_age, 2)] survival_by_age[end]
        @printf "  mean wealth (living): birth = %.3f, end = %.3f\n" mean_wealth_by_age[1] mean_wealth_by_age[end]
        @printf "  mean consumption (surv): birth = %.3f, end = %.3f\n" mean_cons_by_age[1] mean_cons_by_age[end]
        @printf "  life expectancy (Σ survival)= %.3f ages\n" life_expectancy
        # Value-of-life check: θ should rise with wealth at a fixed (young) age.
        θ1 = θ_panel[:, 1]
        @printf "  age-1 survival effort θ*(w): w_min = %.4f, w_max = %.4f (rises with wealth = %s)\n" θ1[1] θ1[end] (θ1[end] > θ1[1])
        # ... and θ should fall with age at fixed wealth (fewer years of life to protect).
        iw = argmin(abs.(w_grid .- p.w0))
        @printf "  θ* at w≈w0: age 1 = %.4f, mid = %.4f, end = %.4f (falls with age = %s)\n" θ_panel[iw, 1] θ_panel[iw, cld(p.N_age, 2)] θ_panel[iw, end] (θ_panel[iw, 1] > θ_panel[iw, end])
    end
    return (; survival_by_age, mean_wealth_by_age, mean_cons_by_age, alive_mass,
              life_expectancy, θ_panel, Λ_panel, V_by_age, w_grid)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving longevity-effort life cycle…")
    @time longevity_life_cycle()
end
