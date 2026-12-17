###################################################################
# Pijoan-Mas (2006) — tâtonnement on the capital-labour ratio     #
###################################################################

# Both factor markets clear, and the firm's prices depend only on κ = K/L, so the steady state is a
# fixed point in κ: price κ, solve the household block, read capital `∫ wealth` and effective
# labour `∫ ε·h`, and move κ toward their ratio. The headline numbers are the prices, mean hours,
# and mean hours by productivity and wealth tercile: hours fall with wealth at every productivity.

include("model.jl")

using Printf

"Mean hours in each tercile of the wealth hours are chosen on (of the whole distribution), for each productivity state."
function hours_by_tercile(m)
    mass_w = vec(sum(m.mass_by_state; dims = 2))
    cum    = cumsum(mass_w) ./ sum(mass_w)
    bounds = (1:findfirst(≥(1/3), cum), findfirst(≥(1/3), cum)+1:findfirst(≥(2/3), cum),
              findfirst(≥(2/3), cum)+1:length(cum))
    return [sum(m.hours_by_state[b, j]) / sum(m.mass_by_state[b, j]) for b in bounds, j in axes(m.mass_by_state, 2)]
end

"""
Solve the Pijoan-Mas steady state by damped tâtonnement on κ = K/L, and report prices, aggregates
and the hours table by wealth tercile and productivity.
"""
function pijoan_mas_steady_state(p = pijoan_mas_params; κ_init = 5.0, update_speed = 0.2, rtol = 2e-3,
                                 max_iter = 60, verbosity = 1)
    hh = pijoan_mas_household(p)
    κ, κ_err, iterations = κ_init, Inf, 0
    res = nothing
    while iterations < max_iter
        env = pijoan_mas_prices(κ, p)
        res = isnothing(res) ? solve_steady_state_given_env!(hh, env) :
                               solve_steady_state_given_env!(hh, env; V_init = res.V, Λ_init = res.Λ)
        κ_implied = res.moments.K_supplied / res.moments.L_supplied
        κ_err = abs(κ_implied - κ) / κ
        iterations += 1
        verbosity > 1 && @printf "  iter %d: κ = %.4f → κ_implied = %.4f\n" iterations κ κ_implied
        κ_err <= rtol && break
        κ += update_speed * (κ_implied - κ)
    end
    converged = κ_err <= rtol
    converged || @warn "Pijoan-Mas tâtonnement stopped at relative error $κ_err after $iterations iterations."

    m     = res.moments
    env   = pijoan_mas_prices(κ, p)
    table = hours_by_tercile(m)
    if verbosity > 0
        @printf "Pijoan-Mas (2006): β = %.3f, σ = %.1f, φ = %.1f, ψ = %.1f, %d hours levels\n" p.β p.σ p.φ p.ψ length(p.hours)
        @printf "  %s in %d outer iterations\n" (converged ? "converged" : "NOT converged") iterations
        @printf "  κ = K/L      = %.4f\n" κ
        @printf "  r            = %.4f\n" env.r
        @printf "  w            = %.4f\n" env.w
        @printf "  K            = %.4f\n" m.K_supplied
        @printf "  L            = %.4f\n" m.L_supplied
        @printf "  mean hours   = %.4f\n" m.total_hours / m.mass
        @printf "  ΣΛ           = %.6f\n" sum(res.Λ)
        @printf "  V finite     = %s\n" all(isfinite, res.V)
        println("  mean hours by wealth tercile (rows) and productivity ε (columns):")
        @printf "                 ε = %.1f   ε = %.1f   ε = %.1f\n" p.y_grid...
        for (name, row) in zip(("poorest third", "middle third", "richest third"), eachrow(table))
            @printf "    %-13s  %.4f    %.4f    %.4f\n" name row...
        end
    end
    return (; κ, env.r, env.w, m, V = res.V, Λ = res.Λ, table, converged, iterations)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Pijoan-Mas (2006) general-equilibrium steady state…")
    @time pijoan_mas_steady_state()
end
