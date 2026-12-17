###################################################################
# CGM life-cycle solve — one chain along an age-indexed env path    #
###################################################################

# The CGM household block (`model.jl`) is one within-period chain of existing
# stages. The finite-horizon solve is the exported
# `solve_transition_given_env_path!` run along the age-indexed env path: one
# backward sweep sets the value backward from the zero terminal continuation,
# then one forward sweep carries the newborn cohort age by age. The age-earnings
# hump `y(age)` rides in `env`.
#
# The chain carries TWO choosing leaves (savings and the risky share). The risky
# share θ*(age) is read as the `mean_risky_share` moment attached at the start of
# the portfolio leaf, which weights θ* by the distribution entering that leaf; the
# solver evaluates the moments against the cohort entering each age. The age
# profile of θ* is the headline output.

include("model.jl")

using Printf

"""
Solve the finite-horizon CGM life-cycle portfolio household with the exported
transition-path solver along the age-indexed env path.

The solver's backward sweep seats both the savings policy and the risky-share
policy on each age (from the terminal `V_{N+1} = 0`, no bequest); its forward
sweep pushes a unit cohort of newborns (endowment `w0_init`, ergodic income)
through the ages. Each age's moments pair with the cohort entering it, so the
block's `mean_wealth` is the age profile, each age-slice carries mass 1, and its
average is the cross-sectional mean wealth; the `mean_risky_share` moment on the
portfolio leaf weights θ* by the distribution entering it, giving the
cohort-weighted share per age.

Returns the stacked `V`/`Λ`, the per-age mean-wealth and mean-consumption
profiles, the per-age cohort-weighted risky-share profile θ*(age), and the
cross-sectional mean wealth.
"""
function cgm_solve(p = cgm_params; verbosity = 1)
    hh = cgm_household(p)
    nw, nε, N = p.N_w, length(p.ε_grid), p.N

    env_age(a) = (; y = age_earnings(a, p))     # portfolio returns are stage params; only y is env-borne

    # Newborns at age 1; terminal continuation V_{N+1} = 0, no bequest #
    #----------------------------------------------------------------#
    π0 = income_stationary(p)
    in_cells = cell_array(start_layout(hh))
    w_grid = getproperty.(in_cells[:, 1], :wealth)
    i0 = argmin(abs.(w_grid .- p.w0_init))       # grid point nearest the newborn endowment
    Λ_0 = zeros(nw, nε)
    Λ_0[i0, :] .= π0                             # newborns: endowment w0_init, ergodic income
    V_T = zeros(nw, nε)

    # The exported solver: backward over ages, then the cohort forward #
    #-----------------------------------------------------------------#
    res = solve_transition_given_env_path!(hh, [env_age(a) for a in 1:N]; Λ_0, V_T)

    V_stack = zeros(nw, nε, N)
    Λ_stack = zeros(nw, nε, N)
    age_mean_wealth      = collect(m.mean_wealth      for m in res.moments_path)
    age_mean_consumption = collect(m.mean_consumption for m in res.moments_path)
    θ_profile            = collect(m.mean_risky_share for m in res.moments_path)
    for a in 1:N
        V_stack[:, :, a] .= res.V_path[a]
        Λ_stack[:, :, a] .= res.Λ_path[a]
    end

    mean_wealth_xsec = sum(age_mean_wealth) / N
    mean_consumption = age_mean_consumption

    if verbosity > 0
        merton = (sum(p.p_risky .* p.R_risky) - p.R_f) /
                 (p.σ * (sum(p.p_risky .* (p.R_risky .- p.R_f).^2) - (sum(p.p_risky .* p.R_risky) - p.R_f)^2))
        @printf "CGM life-cycle portfolio (N = %d, σ = %.1f, β = %.3f, premium = %.3f)\n" N p.σ p.β (sum(p.p_risky .* p.R_risky) - p.R_f)
        @printf "  per-age cohort mass    : min %.6f, max %.6f (target 1.0)\n" minimum(sum(Λ_stack; dims = (1, 2))) maximum(sum(Λ_stack; dims = (1, 2)))
        @printf "  V finite               : %s\n" all(isfinite, V_stack)
        @printf "  mean wealth (x-section): %.4f\n" mean_wealth_xsec
        @printf "  Merton interior share  : %.3f (cap = %.2f)\n" merton last(p.share_bounds)
        println("  age : risky share θ*(age) | mean financial wealth")
        for a in 1:N
            bar = repeat("█", round(Int, 40 * θ_profile[a]))
            @printf "  %3d :  %.3f  %-41s %.3f  c = %.3f\n" a θ_profile[a] bar age_mean_wealth[a] mean_consumption[a]
        end
        @printf "  θ*  young (age 1) = %.3f  →  old (age %d) = %.3f   (Δ = %+.3f)\n" θ_profile[1] N θ_profile[N] (θ_profile[N] - θ_profile[1])
    end

    return (; V = V_stack, Λ = Λ_stack,
              mean_wealth = mean_wealth_xsec,
              age_mean_wealth, age_mean_consumption = mean_consumption, θ_profile)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving finite-horizon CGM life-cycle portfolio household…")
    @time cgm_solve()
end
