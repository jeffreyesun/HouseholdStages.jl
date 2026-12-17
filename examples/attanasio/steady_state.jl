#################################################
# Attanasio (2000) — steady state, partial eq.  #
#################################################

# Returns and the wage are exogenous, so the steady state is one inner V/Λ solve. The headline
# numbers are the yearly adjustment rate, the adjustment hazard by the value of the car held, and
# the average car traded in against the average car bought: the (S,s) band.

include("model.jl")

using Printf

"""
Solve the car-and-liquid steady state and report the adjustment rate, the hazard by current car
value, and the mean old and new car values among adjusters.
"""
function attanasio_steady_state(p = attanasio_params; verbosity = 1)
    hh  = attanasio_household(p)
    res = solve_steady_state_given_env!(hh, attanasio_env(p))
    m   = res.moments

    adjusting  = sum(m.adjusting)
    hazard     = m.adjusting ./ max.(m.mass_by_car, eps())
    old_car    = m.old_car_adjust / adjusting
    new_car    = m.new_car_adjust / adjusting

    if verbosity > 0
        @printf "Attanasio (2000) car (S,s): β = %.2f, σ = %.1f, F = %.2f, τ = %.2f, δ = %.2f\n" p.β p.σ p.F p.τ p.δ
        @printf "  ΣΛ               = %.6f\n" sum(res.Λ)
        @printf "  V finite         = %s\n" all(isfinite, res.V)
        @printf "  mean liquid      = %.4f\n" m.mean_liquid
        @printf "  mean car value   = %.4f\n" m.mean_car
        @printf "  adjustment rate  = %.4f per year\n" adjusting
        println("  adjustment hazard by car value held:")
        for (d, share, h) in zip(p.car_values, m.mass_by_car, hazard)
            @printf "    car = %.2f  (share %.3f)  →  P(adjust) = %.4f\n" d share h
        end
        @printf "  share at the top car value (%.2f) = %.4f\n" p.car_values[end] m.mass_by_car[end]
        @printf "  adjusters: mean car traded in = %.4f, mean car bought = %.4f\n" old_car new_car
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, m.mean_liquid, m.mean_car,
              adjustment_rate = adjusting, hazard, old_car, new_car)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Attanasio (2000) car (S,s) steady state…")
    @time attanasio_steady_state()
end
