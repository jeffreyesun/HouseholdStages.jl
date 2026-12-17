###############################################################
# DFJ solve — finite-horizon backward + shrinking-cohort sweep #
###############################################################

# A retired cohort has no stationary steady state: the exported
# `solve_transition_given_env_path!` gives a single backward sweep over ages
# (`a = N…1`) followed by a forward cohort simulation (`a = 1…N`). The block is
# one age chain (`model.jl`), and the solver runs on that chain: the per-age env
# path supplies age `a`, rate `r` and the pension, so the backward sweep threads
# each age-(a+1)'s continuation into age `a` and the forward sweep carries the
# newly retired cohort, leaking the dying fraction at every age. The COHORT
# SHRINKS with age — correct here (a retired cohort dies out; there is no entry).
#
# The headline objects are the block's own moments: mean wealth among survivors
# by age (the slow-dissaving asset profile that the medical-expense risk
# produces) and the surviving-mass profile (the cohort's mortality curve).

include("model.jl")

using Printf

"""
Solve the DFJ retired-cohort life-cycle model with the exported path solver on
one age chain: a backward sweep over ages with terminal value zero, then a
forward cohort simulation in which mass leaks to mortality each age. Newborns
(newly retired) start at assets `p.w_init` with the stationary health
distribution. Returns the age-1 value, the per-age survivor mean-wealth profile,
the surviving-mass (mortality) profile, and the stacked distribution.
"""
function dfj_solve(p = dfj_params; verbosity = 1)
    chain   = dfj_age_chain(p)
    nw, nh, N = p.N_w, size(p.P_h, 1), p.N

    env_age(a) = (; r = p.r, age = a, pension = p.pension)
    wgrid = getproperty.(cell_array(start_layout(chain))[:, 1, 1, 1], :wealth)

    # Newborns: newly-retired at age 1, assets at the nearest grid node #
    #------------------------------------------------------------------#
    π0 = dfj_health_stationary(p)
    iw = argmin(abs.(wgrid .- p.w_init))
    Λ_0 = zeros(nw, nh, 1, 1)
    @views for j in 1:nh
        Λ_0[iw, j, 1, 1] = π0[j]
    end
    V_T = zeros(nw, nh, 1, 1)                       # no continuation beyond the last age

    # Backward over ages, then the cohort forward through the mortality leak #
    #-----------------------------------------------------------------------#
    res = solve_transition_given_env_path!(chain, [env_age(a) for a in 1:N]; Λ_0, V_T)

    V_finite      = all(isfinite, res.V_path[1])
    mass_by_age   = [only(m.surviving_mass) for m in res.moments_path]
    age_mean_wlth = [only(m.mean_wealth) / max(mass, eps())
                     for (m, mass) in zip(res.moments_path, mass_by_age)]

    Λ_stack = zeros(nw, nh, N)
    for a in 1:N
        Λ_stack[:, :, a] .= dropdims(res.Λ_path[a]; dims = (3, 4))
    end

    if verbosity > 0
        @printf "De Nardi–French–Jones retired cohort (N = %d, σ = %.1f, r = %.3f, β = %.3f)\n" N p.σ p.r p.β
        @printf "  V finite                : %s\n" V_finite
        @printf "  surviving mass age 1→N  : %.4f → %.4f\n" mass_by_age[1] mass_by_age[N]
        @printf "  mean wealth age 1→N     : %.4f → %.4f\n" age_mean_wlth[1] age_mean_wlth[N]
        @printf "  asset half-life reached : age %d (wealth first ≤ ½·initial)\n" something(findfirst(<=(0.5 * age_mean_wlth[1]), age_mean_wlth), N)
        @printf "  mean medical (good/bad) at age %d: %.3f / %.3f\n" N dfj_medical(1, N, p) dfj_medical(2, N, p)
        @printf "  survival (good/bad) at age %d   : %.3f / %.3f\n" N dfj_survival(1, N, p) dfj_survival(2, N, p)
        println("  per-age survivor wealth profile:")
        for a in 1:N
            @printf "    age %2d : mass %.4f   mean wealth %.4f\n" a mass_by_age[a] age_mean_wlth[a]
        end
    end

    return (; V = res.V_path[1], Λ = Λ_stack, mass_by_age,
              age_mean_wealth = age_mean_wlth, V_finite)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving De Nardi–French–Jones retired cohort…")
    @time dfj_solve()
end
