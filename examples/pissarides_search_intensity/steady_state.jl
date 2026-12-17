###########################################################################
# Pissarides (2000), ch. 5 — search intensity in a symmetric equilibrium   #
###########################################################################

# The worker takes the average intensity s̄ as given, and in equilibrium it equals the
# intensity the worker chooses: more search by others crowds the matching function and
# lowers λ. At a given tightness θ = v/u the driver iterates s̄ to that fixed point. Under
# free entry at a given wage, κ = q·β·J pins tightness per efficiency unit of search,
# θ/s̄, so λ is fixed by the firm side alone; one solve gives s̄, and vacancies follow
# search, v/u = (θ/s̄)·s̄.

include("model.jl")

using Printf


# Solving the block #
#-------------------#

"""
Solve the worker block at tightness `θ` and average intensity `s̄`, adding the chosen
job-finding probability `p*` and intensity `s* = p*/λ` of the unemployed.
"""
function pissarides_search_solve(hh, θ, s̄, p = pissarides_search_params)
    env = pissarides_search_env(θ, s̄, p)
    res = solve_steady_state_given_env!(hh, env)
    p_star = res.policies.p_find[1]
    return (; res..., θ, s̄, env.λ, p_star, s_star = p_star / env.λ)
end

"""
The symmetric equilibrium at tightness `θ`: damped iteration of the average intensity `s̄` on
the intensity the worker chooses against it.
"""
function pissarides_symmetric(p = pissarides_search_params; θ = 1.0, s̄ = 1.0, damping = 0.5, tol = 1e-10, maxiter = 200)
    hh = pissarides_search_household(p)
    for _ in 1:maxiter
        sol = pissarides_search_solve(hh, θ, s̄, p)
        abs(sol.s_star - s̄) < tol && return sol
        s̄ = (1 - damping) * s̄ + damping * sol.s_star
    end
    error("pissarides_symmetric: the average intensity did not converge in $maxiter iterations")
end

"""
The free-entry equilibrium at the wage `p.w`: free entry fixes `θ/s̄`, the worker's intensity
at that `λ` is the average, and tightness is `θ = (θ/s̄)·s̄`.
"""
function pissarides_free_entry(p = pissarides_search_params)
    ratio = free_entry_ratio(p)
    sol   = pissarides_search_solve(pissarides_search_household(p), ratio, 1.0, p)   # λ depends on θ/s̄ alone
    return (; sol..., θ = ratio * sol.s_star, s̄ = sol.s_star, q = filling_rate(ratio, 1.0, p))
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = pissarides_search_params

    println("Symmetric equilibrium, s̄ = s*, across tightness θ = v/u:")
    println("      θ        s*        λ        p*   unemployment   δ/(δ+p*)        ΣΛ")
    @time for θ in (0.25, 0.5, 1.0, 2.0)
        eq = pissarides_symmetric(p; θ)
        @printf "  %5.2f   %7.4f   %6.4f   %7.4f   %12.4f   %8.4f   %.6f\n" θ eq.s_star eq.λ eq.p_star eq.moments.unemployment p.δ / (p.δ + eq.p_star) sum(eq.Λ)
    end

    base    = pissarides_symmetric(p)
    crowded = pissarides_search_solve(pissarides_search_household(p), 1.0, 2 * base.s_star, p)
    @printf "\nAt θ = 1, doubling the others' intensity lowers λ from %.4f to %.4f and one worker's s* from %.4f to %.4f.\n" base.λ crowded.λ base.s_star crowded.s_star

    fe = pissarides_free_entry(p)
    println("\nFree entry at w = $(p.w), y = $(p.y), κ = $(p.κ):")
    @printf "  θ/s̄ = %.4f, q = %.4f, λ = %.4f\n" free_entry_ratio(p) fe.q fe.λ
    @printf "  s* = %.4f, p* = %.4f, θ = v/u = %.4f, unemployment = %.4f, ΣΛ = %.6f\n" fe.s_star fe.p_star fe.θ fe.moments.unemployment sum(fe.Λ)
end
