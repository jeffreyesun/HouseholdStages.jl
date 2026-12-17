#############################################################
# Gertler steady state — partial equilibrium                 #
#############################################################

# The interest rate and the wage are exogenous, so the outer loop is a single inner V/Λ solve. The
# general equilibrium of Gertler's paper, with capital and a government, is the caller's.

include("model.jl")

using Printf

"Mass-weighted least-squares slope of `y` on `x`."
function weighted_slope(x, y, w)
    x̄, ȳ = sum(w .* x) / sum(w), sum(w .* y) / sum(w)
    return sum(w .* (x .- x̄) .* (y .- ȳ)) / sum(w .* (x .- x̄) .^ 2)
end

"Marginal propensity to consume out of cash on hand for one status: the mass-weighted slope of mean consumption on cash across wealth nodes."
function mpc(m, status)
    mass = m.mass[:, status]
    held = mass .> 1e-12
    return weighted_slope(m.cash[held, status] ./ mass[held], m.consumption[held, status] ./ mass[held], mass[held])
end

"""
Solve the worker–retiree block at `(r, w)` and report the population and mean wealth of each
status, and each status's marginal propensity to consume out of cash on hand.
"""
function gertler_steady_state(p = gertler_params; r = 0.03, w = 1.0, verbosity = 1)
    hh  = gertler_household(p)
    env = gertler_env(; r, w)
    res = solve_steady_state_given_env!(hh, env; lambda_tol = 1e-10)
    m   = res.moments

    mean_wealth  = m.wealth ./ m.pop                       # [worker, retiree]
    mpcs         = (mpc(m, WORKER), mpc(m, RETIREE))

    if verbosity > 0
        @printf "Gertler worker–retiree steady state (ω = %.3f, γ = %.2f, r = %.3f, β = %.2f)\n" p.ω p.γ r p.β
        @printf "  ΣΛ                          = %.6f\n" sum(res.Λ)
        @printf "  workers / retirees          = %.4f / %.4f   (theory %.4f / %.4f)\n" m.pop[1] m.pop[2] newborn_mass(p) / (1 - p.ω) newborn_mass(p) * p.γ / (1 - p.γ)
        @printf "  mean wealth worker / retiree = %.4f / %.4f\n" mean_wealth[1] mean_wealth[2]
        @printf "  retirees' share of wealth    = %.4f\n" m.wealth[2] / sum(m.wealth)
        @printf "  MPC worker / retiree        = %.4f / %.4f\n" mpcs[1] mpcs[2]
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, moments = m, mean_wealth, mpcs, history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Gertler worker–retiree steady state…")
    @time gertler_steady_state()
end
