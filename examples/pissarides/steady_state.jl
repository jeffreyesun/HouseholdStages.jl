###########################################################################
# Pissarides (1992) — free-entry steady state and persistence              #
###########################################################################

# The thin-market feedback lives here. The steady state iterates tightness to the
# free-entry condition θ = (A·J̄/κ)^(1/η), J̄ read off the household block's matches by
# skill. The transition imposes a one-period collapse of job creation, θ_1 = θ*/2, then
# lets free entry set θ_t from period 2 on, iterating the tightness path to a fixed
# point: the young left unemployed by the shock search as unskilled old workers, so
# firms expect less from a match, post fewer vacancies, and unemployment persists.

include("model.jl")

using Printf

"Solve the worker block at tightness `θ`."
pissarides_solve(hh, θ) = solve_steady_state_given_env!(hh, pissarides_env(θ))

"The free-entry steady state: damped iteration of θ on the free-entry tightness."
function pissarides_steady_state(p = pissarides_params; θ = 1.0, damping = 0.5, tol = 1e-9, maxiter = 200)
    hh = pissarides_household(p)
    for it in 1:maxiter
        θ_new = free_entry_tightness(expected_job_value(pissarides_solve(hh, θ).moments, p), p)
        abs(θ_new - θ) < tol && return (; hh, θ = θ_new, pissarides_solve(hh, θ_new)..., iterations = it)
        θ = (1 - damping) * θ + damping * θ_new
    end
    error("pissarides_steady_state: tightness did not converge in $maxiter iterations")
end

"""
The path after a one-period collapse of job creation, `θ_1 = shock·θ*`. With `free_entry`, θ_t
for `t ≥ 2` is iterated to the free-entry condition along the path; without it, θ_t = θ*.
"""
function pissarides_shock(ss, p = pissarides_params; shock = 0.5, T = 10, free_entry = true,
                          damping = 0.5, tol = 1e-9, maxiter = 200)
    θ = fill(ss.θ, T); θ[1] = shock * ss.θ
    for _ in 1:maxiter
        path  = solve_transition_given_env_path!(ss.hh, pissarides_env.(θ); Λ_0 = ss.Λ, V_T = ss.V)
        free_entry || return (; θ, path.moments_path)
        θ_new = [t == 1 ? θ[1] : free_entry_tightness(expected_job_value(path.moments_path[t], p), p) for t in 1:T]
        maximum(abs.(θ_new .- θ)) < tol && return (; θ, path.moments_path)
        θ .= (1 - damping) .* θ .+ damping .* θ_new
    end
    error("pissarides_shock: the tightness path did not converge in $maxiter iterations")
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = pissarides_params
    @time begin
        ss = pissarides_steady_state(p)
        ge = pissarides_shock(ss, p)
        pe = pissarides_shock(ss, p; free_entry = false)
    end
    m = ss.moments
    p_find = m.emp_post ./ max.(m.unemp_pre .+ m.emp_pre, eps())   # p*, by (skill, age)

    println("Pissarides free-entry steady state:")
    @printf "  ΣΛ                       = %.6f\n" sum(ss.Λ)
    @printf "  θ*                       = %.4f  (%d iterations)\n" ss.θ ss.iterations
    @printf "  unemployment young / old = %.4f / %.4f  (each cohort has mass 0.5)\n" m.unemp_young m.unemp_old
    @printf "  unskilled among the old  = %.4f\n" m.low_old
    @printf "  p*: young skilled %.4f, old skilled %.4f, old unskilled %.4f\n" p_find[1, 1] p_find[1, 2] p_find[2, 2]

    println("\nA one-period collapse of job creation, θ_1 = θ*/2:")
    println("  period   θ (free entry)   unemployment   unskilled old   |   unemployment, θ held at θ*")
    for t in 1:6
        g, q = ge.moments_path[t], pe.moments_path[t]
        @printf "  %6d   %14.4f   %12.4f   %13.4f   |   %10.4f\n" t ge.θ[t] g.unemp_young + g.unemp_old g.low_old q.unemp_young + q.unemp_old
    end
end
