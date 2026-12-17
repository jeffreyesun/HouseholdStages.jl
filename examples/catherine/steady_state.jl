####################################################################
# Catherine life-cycle solve — boom vs recession comparison         #
####################################################################

# A life-cycle solve is the exported `solve_transition_given_env_path!` run
# over the per-age env path: one backward sweep across ages (`a = N…1`), then
# one forward sweep in which the newborn cohort is carried `a = 1…N`. The
# aggregate state `z` is fixed over the cohort's life, so the whole solve runs
# twice (every age facing the boom transition, then every age facing the
# recession transition) and the two are compared. The income `MarkovStage`'s
# env-closure re-seats its transition whenever `env.z` changes, so the two
# solves differ only through the conditional variance of income.
#
# All outer-loop logic is example-side; the household block (`model.jl`) is
# the one-period CGM chain with no bespoke stage. The θ*(age) profile reads the
# block's own `risky_share_mass` moment, the cohort-weighted risky share at the
# portfolio input.

include("model.jl")

using Printf

"""
Solve the Catherine life-cycle portfolio household at a FIXED aggregate state
`z` (`:boom` / `:recession`) by running the one-period block along the per-age
env path. The income transition is re-seated to `catherine_T(z)` through the
env-closure at every age; newborns draw from that state's stationary income
distribution and enter with the `w0_init` financial endowment. Returns the
stacked `V`/`Λ`, the cross-sectional mean wealth, the per-age mean-wealth
profile, and the per-age risky-share profile θ*(age), each read off the
solver's per-period moments.
"""
function catherine_solve(z::Symbol, p = catherine_params; hh = catherine_household(p), verbosity = 1)
    nw, nε, N = layout_size(start_layout(hh))[1], length(p.y_grid), p.N

    env_age(a) = (; y = age_earnings(a, p), z)

    # Newborns at age 1; terminal continuation value V_{N+1} = 0, no bequest #
    #-----------------------------------------------------------------------#
    π0 = income_stationary(z, p)
    in_cells = cell_array(start_layout(hh))
    w_grid = getproperty.(in_cells[:, 1], :wealth)
    i0 = argmin(abs.(w_grid .- p.w0_init))
    Λ_0 = zeros(nw, nε)
    Λ_0[i0, :] .= π0
    V_T = zeros(nw, nε)

    # The exported solver: backward over ages, then the cohort forward #
    #-----------------------------------------------------------------#
    res = solve_transition_given_env_path!(hh, [env_age(a) for a in 1:N]; Λ_0, V_T)

    V_stack = zeros(nw, nε, N)
    Λ_stack = zeros(nw, nε, N)
    age_mean_wealth    = collect(m.mean_wealth for m in res.moments_path)
    age_mean_consumption = collect(m.mean_consumption for m in res.moments_path)
    θ_profile = [m.cohort_mass > 0 ? m.risky_share_mass / m.cohort_mass : NaN
                 for m in res.moments_path]
    for a in 1:N
        V_stack[:, :, a] .= res.V_path[a]
        Λ_stack[:, :, a] .= res.Λ_path[a]
    end

    mean_wealth_xsec = sum(age_mean_wealth) / N

    if verbosity > 0
        @printf "  z = %-10s : mean wealth (x-sec) = %.4f, θ* young/peak/old = %.3f / %.3f / %.3f\n" string(z) mean_wealth_xsec θ_profile[1] maximum(θ_profile) θ_profile[N-1]
    end
    return (; z, V = V_stack, Λ = Λ_stack, mean_wealth = mean_wealth_xsec, age_mean_wealth,
              age_mean_consumption, θ_profile)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p  = catherine_params
    hh = catherine_household(p)
    println("Catherine (2022): countercyclical risk + life-cycle portfolio — boom vs recession")
    @printf "  σ_recession = %.2f > σ_boom = %.2f (ρ = %.2f fixed), CRRA σ = %.1f, premium = %.3f, Merton ≈ %.3f\n" p.σ_recession p.σ_boom p.ρ p.σ (sum(p.p_risky .* p.R_risky) - p.R_f) ((sum(p.p_risky .* p.R_risky) - p.R_f) / (p.σ * (sum(p.p_risky .* (p.R_risky .- p.R_f).^2) - (sum(p.p_risky .* p.R_risky) - p.R_f)^2)))
    @time begin
        boom = catherine_solve(:boom,      p; hh)
        rec  = catherine_solve(:recession, p; hh)
    end

    println("\n  age :  θ*(boom)  θ*(rec)  Δθ   | wealth(boom)  wealth(rec)  | consumption")
    for a in 1:p.N
        @printf "  %3d :   %.3f     %.3f   %+.3f |   %6.3f       %6.3f  |  c %6.3f  %6.3f\n" a boom.θ_profile[a] rec.θ_profile[a] (rec.θ_profile[a] - boom.θ_profile[a]) boom.age_mean_wealth[a] rec.age_mean_wealth[a] boom.age_mean_consumption[a] rec.age_mean_consumption[a]
    end
    @printf "\n  mean wealth : boom %.4f, recession %.4f  (Δ = %+.4f, %.1f%% more self-insurance in recession)\n" boom.mean_wealth rec.mean_wealth (rec.mean_wealth - boom.mean_wealth) (100 * (rec.mean_wealth / boom.mean_wealth - 1))
end
