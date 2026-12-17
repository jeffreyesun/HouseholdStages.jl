#####################################################################
# Shavell and Weiss (1979) — steady state under alternative paths    #
#####################################################################

# Tightness is fixed, so each benefit path needs one inner V/Λ solve. The planner's
# problem is the caller's: for each rate of decline of the benefit path, a bisection on
# the path's level holds per-period benefit spending at the flat path's, and the value of
# a newly unemployed worker is compared across paths.

include("model.jl")

using Printf

"""
Solve the worker block under benefit path `b`, the flat path by default: the unemployment rate, mean spell, spending,
the job-finding probability `p*` by spell length (read from the matching flow's mass
moments), and the value of a newly unemployed worker.
"""
function shavell_weiss_steady_state(p = shavell_weiss_params, b = benefit_path(p.b_flat, 0.0, p))
    hh  = shavell_weiss_household(p)
    res = solve_steady_state_given_env!(hh, shavell_weiss_env(b, p))
    m   = res.moments
    p_find     = 1 .- m.unemp_post ./ max.(m.unemp_pre .+ p.δ .* m.emp_pre, eps())   # by spell
    V_new_unemp = res.V[1, 1]                                  # spell 1, unemployed
    return (; res.V, res.Λ, m.unemployment, mean_spell = m.spell_sum / m.unemployment,
              m.spending, p_find, V_new_unemp, res.history)
end

"""
The level of the declining path with rate `decline` whose steady-state spending equals
`target`, by bisection on the level (the caller's budget constraint).
"""
function level_at_spending(decline, target, p = shavell_weiss_params; lo = 0.05, hi = 3.0, tol = 1e-7)
    for _ in 1:60
        mid = (lo + hi) / 2
        shavell_weiss_steady_state(p, benefit_path(mid, decline, p)).spending < target ? (lo = mid) : (hi = mid)
        hi - lo < tol && break
    end
    return (lo + hi) / 2
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = shavell_weiss_params

    println("Shavell–Weiss: flat benefit path b = $(p.b_flat)")
    flat = shavell_weiss_steady_state(p)
    @printf "  ΣΛ                = %.6f\n" sum(flat.Λ)
    @printf "  unemployment      = %.4f\n" flat.unemployment
    @printf "  mean spell        = %.3f\n" flat.mean_spell
    @printf "  spending          = %.5f\n" flat.spending
    @printf "  p* by spell       = %s\n"   join((@sprintf("%.3f", x) for x in flat.p_find), " ")

    println("\nDeclining paths at the flat path's spending:")
    println("  decline   level    b[1]→b[end]      unemp   spell   p*[1]→p*[end]   V(new unemp)")
    for decline in (0.0, 0.05, 0.10, 0.20, 0.40)
        level = level_at_spending(decline, flat.spending, p)
        b  = benefit_path(level, decline, p)
        ss = shavell_weiss_steady_state(p, b)
        @printf "  %5.2f    %6.4f   %5.3f→%5.3f    %6.4f  %6.3f   %5.3f→%5.3f     %9.5f\n" decline level b[1] b[end] ss.unemployment ss.mean_spell ss.p_find[1] ss.p_find[end] ss.V_new_unemp
    end
end
