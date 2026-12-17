#################################################################
# Becker marriage capital — finite-horizon cohort, path solve     #
#################################################################

# Partial equilibrium (the value of match surplus `R` is exogenous), so there is no
# market to clear. The finite-horizon within-match life cycle is the exported
# `solve_transition_given_env_path!` run along the duration-indexed `env` path: one
# backward sweep from the zero terminal continuation seats each duration's
# match-investment policy `m ↦ m'(m)` at its env `(; R, a = efficiency_at_age(t))`,
# then one forward sweep carries the newlywed cohort through the durations. The
# duration-specific investment efficiency rides in `env`; the household block
# itself (`model.jl`) is the two-stage composition of existing stages.
#
# The separation `MarkovStage`'s backward weights the married continuation by
# `stay(m)` (higher match capital ⇒ more future value, the demand-for-match-capital
# margin), with the separated state absorbing at value 0. A couple "born" married
# at `m0` (a point mass on the married slice) is pushed through: each period the
# separation draw moves a `1−stay(m)` share of the married mass into the absorbing
# separated state, so the married sub-mass traces the separation curve over the
# relationship. Total mass on the `(match_capital, married)` grid is conserved (it
# accumulates in `separated`); the married marginal is the surviving couples'
# match-capital distribution.

include("model.jl")

using Printf

"""
Solve the Becker marriage-capital within-match life cycle with the exported
transition-path solver at the exogenous surplus value `R`. The `env` path carries
the duration-specific investment efficiency, and the block's `at_start` moments
pair with the cohort entering each duration. Returns the duration profiles of the
married rate (`married_by_age`) and mean match capital among still-married couples
(`mean_capital_by_age`), the cross-section panel `Λ_panel` (`N_m × 2 × N_age`, one
slab per duration), the per-age value arrays `V_by_age`, and lifetime moments.
"""
function marriage_life_cycle(p = marriage_params; verbosity = 1)
    hh      = marriage_household(p)
    m_axis  = GriddedContinuous(p.m_min, p.m_max, p.N_m)
    m_grid  = collect(Float64, axisvalues(m_axis))
    cells   = cell_array(end_layout(hh))                 # (N_m, 2) cells: (:match_capital, :married)

    env_at(t) = (; R = p.R, a = efficiency_at_age(t, p))

    # Newlywed cohort and terminal continuation: a unit point mass "born" MARRIED at
    # the grid point nearest m0, and V = 0 past the last duration (no bequest).
    i0 = argmin(abs.(m_grid .- p.m0))
    Λ_0 = zeros(p.N_m, 2); Λ_0[i0, 1] = 1.0                 # married (col 1), capital ≈ m0
    V_T = zeros(p.N_m, 2)

    # The exported solver: seat V backward down the durations, push Λ forward #
    #-----------------------------------------------------------------------#
    res = solve_transition_given_env_path!(hh, [env_at(t) for t in 1:p.N_age]; Λ_0, V_T)

    V_by_age    = res.V_path[1:p.N_age]                     # value at the START of each duration
    Λ_panel     = cat(res.Λ_path[1:p.N_age]...; dims = 3)   # duration-t marginal (start of duration t)
    married_mass = [m.married_rate       for m in res.moments_path]   # ∫ 1{married} dΛ by duration
    capital_mass = [m.mean_match_capital for m in res.moments_path]   # ∫ m·1{married} dΛ by duration

    married_by_age      = married_mass                                       # cohort starts at mass 1
    mean_capital_by_age = capital_mass ./ max.(married_mass, eps())          # per-couple among married
    expected_duration   = sum(married_mass)                                  # Σ_t survival = expected relationship length

    if verbosity > 0
        total_mass = vec(sum(Λ_panel; dims = (1, 2)))
        @printf "Becker marriage-capital life cycle (N_age = %d, γ = %.2f, δ = %.2f, R = %.2f)\n" p.N_age p.γ p.δ p.R
        @printf "  total grid mass (every duration) = %.6f … %.6f (conserved)\n" minimum(total_mass) maximum(total_mass)
        @printf "  V finite everywhere              = %s\n" all(all.(isfinite, V_by_age))
        @printf "  married rate: dur 1 / mid / end  = %.4f / %.4f / %.4f\n" married_by_age[1] married_by_age[cld(p.N_age, 2)] married_by_age[end]
        @printf "  separation hazard 1−stay(m): low m=%.2f / high m=%.2f = %.4f / %.4f\n" m_grid[1] m_grid[end] (1 - retention_prob(m_grid[1], p)) (1 - retention_prob(m_grid[end], p))
        @printf "  mean match capital (married): marriage = %.3f, end = %.3f\n" mean_capital_by_age[1] mean_capital_by_age[end]
        @printf "  peak mean match capital (married)= %.3f (duration %d)\n" maximum(mean_capital_by_age) argmax(mean_capital_by_age)
        @printf "  expected relationship length     = %.3f periods\n" expected_duration
    end
    return (; married_by_age, mean_capital_by_age, married_mass, expected_duration,
              Λ_panel, V_by_age, m_grid, cells)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving Becker marriage-specific capital within-match life cycle…")
    @time marriage_life_cycle()
end
