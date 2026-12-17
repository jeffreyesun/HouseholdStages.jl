###############################################################
# Prescott, Rogerson and Wallenius (2009) — life-cycle hours   #
###############################################################

# The return is exogenous, so the stationary cross-section of ages is one inner V/Λ solve: the
# value converges in `N` backward sweeps, since each sweep carries the terminal condition one age
# further back. The headline numbers are the hours profile over the life cycle and the hours
# chosen by those who work: a long workweek, and an abrupt retirement.

include("model.jl")

using Printf

"""
Solve the life-cycle steady state and report hours and participation by age, the distribution of
hours among workers, and the last age at which anyone works.
"""
function prw_steady_state(p = prw_params; verbosity = 1)
    hh  = prw_household(p)
    res = solve_steady_state_given_env!(hh, prw_env(p))
    m   = res.moments

    hours_by_age   = m.hours_by_age ./ m.mass_by_age
    work_by_age    = m.workers_by_age ./ m.mass_by_age
    worker_hours   = ifelse.(m.workers_by_age .> 1e-8, m.hours_by_age ./ m.workers_by_age, 0.0)
    worker_share   = m.mass_by_hours[2:end] ./ sum(m.mass_by_hours[2:end])
    last_work_age  = findlast(>(0.01), work_by_age)

    if verbosity > 0
        @printf "Prescott–Rogerson–Wallenius (2009): β = %.2f, r = %.2f, α = %.2f, h̄ = %.2f, N = %d\n" p.β p.r p.α p.h̄ p.N
        @printf "  ΣΛ          = %.6f\n" sum(res.Λ)
        @printf "  V finite    = %s\n" all(isfinite, res.V)
        @printf "  mean wealth = %.4f\n" m.mean_wealth
        println("  age   e(a)    P(work)  mean hours  hours | work")
        for a in 1:p.N
            @printf "  %3d   %.3f   %.3f    %.3f       %.3f\n" 18 + 2a efficiency(a, p) work_by_age[a] hours_by_age[a] worker_hours[a]
        end
        println("  hours chosen by workers (share of worker mass):")
        for (h, s) in zip(p.hours[2:end], worker_share)
            @printf "    h = %.2f  →  %.4f\n" h s
        end
        @printf "  last working age = %d, hours at that age among workers = %.3f\n" 18 + 2last_work_age worker_hours[last_work_age]
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, hours_by_age, work_by_age, worker_hours, worker_share, last_work_age)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Prescott–Rogerson–Wallenius (2009) life-cycle steady state…")
    @time prw_steady_state()
end
