#################################################################
# Campbell and Cocco steady state — partial equilibrium         #
#################################################################

# The liquid return, the mortgage rate and the house-price process are exogenous, so the outer loop
# is a single inner V/Λ fixed-point solve. The default and prepayment rates are read off the moments
# the block attaches just after the choice.

include("model.jl")

using Printf

"""
Solve the mortgage block at its exogenous prices and report the default and prepayment rates among
mortgagors, overall, by house-price state, by whether the loan is underwater, and among underwater
loans by income state.
"""
function campbell_cocco_steady_state(p = campbell_cocco_params; verbosity = 1)
    hh  = campbell_cocco_household(p)
    res = solve_steady_state_given_env!(hh, (;))
    m   = res.moments

    default_rate      = sum(m.defaults) / sum(m.mortgagors)
    prepay_rate       = sum(m.prepays)  / sum(m.mortgagors)
    default_by_hp     = m.defaults ./ m.mortgagors
    default_under     = sum(m.defaults_under) / sum(m.mortgagors_under)
    default_above     = (sum(m.defaults) - sum(m.defaults_under)) / (sum(m.mortgagors) - sum(m.mortgagors_under))
    under_by_income   = m.defaults_under ./ m.mortgagors_under

    if verbosity > 0
        @printf "Campbell–Cocco mortgage steady state (r_m = %.3f, ρ = %.3f, χ = %.2f, LTV₀ = %.2f)\n" p.r_m p.ρ p.χ p.ltv0
        @printf "  ΣΛ                        = %.6f\n" sum(res.Λ)
        @printf "  mean liquid wealth        = %.4f\n" m.mean_wealth
        @printf "  mean mortgage balance     = %.4f\n" m.mean_mortgage
        @printf "  owners                    = %.4f\n" m.owners
        @printf "  default rate              = %.4f\n" default_rate
        @printf "  prepayment rate           = %.4f\n" prepay_rate
        @printf "  default rate by hp %s = [%s]\n" string(p.hp_grid) join((@sprintf("%.4f", x) for x in default_by_hp), ", ")
        @printf "  default rate, underwater  = %.4f   (m > house value)\n" default_under
        @printf "  default rate, above water = %.4f\n" default_above
        @printf "  underwater default by y %s = [%s]\n" string(p.y_grid) join((@sprintf("%.4f", x) for x in under_by_income), ", ")
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, moments = m, default_rate, prepay_rate, default_by_hp,
              default_under, default_above, under_by_income, history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Campbell–Cocco mortgage steady state…")
    @time campbell_cocco_steady_state()
end
