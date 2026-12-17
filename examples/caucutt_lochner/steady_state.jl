#######################################################################
# Caucutt and Lochner — stationary dynasty and an early-investment subsidy #
#######################################################################

# The dynasty is a stationary problem: `solve_steady_state_given_env!` finds its value and the
# stationary distribution of dynasties over wealth and human capital, at fixed `r` and `w`. The
# run then subsidises early investment by a quarter, in an economy where the investments are dynamic
# complements and in one where they are substitutes: cheaper early investment raises late
# investment in the first and lowers it in the second.

include("model.jl")

using Printf


"Solve the Caucutt–Lochner dynasty and summarise the two investments."
function caucutt_lochner_steady_state(p = caucutt_lochner_params)
    hh  = caucutt_lochner_household(p)
    res = solve_steady_state_given_env!(hh, caucutt_lochner_env(p))
    m   = res.moments
    var_e = m.mean_Ie2 - m.mean_Ie^2
    var_l = m.mean_Il2 - m.mean_Il^2
    corr  = min(var_e, var_l) > 1e-12 ? (m.mean_IeIl - m.mean_Ie * m.mean_Il) / sqrt(var_e * var_l) : NaN
    return (; res, m, corr, p)
end

function report(sol, label)
    (; res, m, corr, p) = sol
    @printf "%s (p_e = %.2f, p_l = %.2f)\n" label p.p_e p.p_l
    @printf "  ΣΛ                        = %.6f\n" sum(res.Λ)
    @printf "  VFI iters / Λ iters       = %d / %d\n" res.history.vfi_iters res.history.lambda_iters
    @printf "  mean early investment     = %.4f\n" m.mean_Ie
    @printf "  mean late investment      = %.4f\n" m.mean_Il
    @printf "  corr(early, late)         = %.3f\n" corr
    @printf "  share at the top I level  = %.4f\n" m.top_I
    @printf "  mean human capital        = %.4f\n" m.mean_h
    @printf "  mean wealth (bequest)     = %.4f\n" m.mean_wealth
end


if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Caucutt–Lochner dynasty…")
    @time base = caucutt_lochner_steady_state()
    subsidy    = caucutt_lochner_steady_state(CaucuttLochnerParams(p_e = 0.75))
    subst      = caucutt_lochner_steady_state(CaucuttLochnerParams(φ = 0.9))
    subst_sub  = caucutt_lochner_steady_state(CaucuttLochnerParams(φ = 0.9, p_e = 0.75))
    report(base, "Complements, baseline")
    report(subsidy, "Complements, early investment subsidised")
    report(subst, "Substitutes, baseline")
    report(subst_sub, "Substitutes, early investment subsidised")
    @printf "\nLate investment under an early subsidy:\n"
    @printf "  complements (φ = %.1f): %.4f → %.4f\n" base.p.φ base.m.mean_Il subsidy.m.mean_Il
    @printf "  substitutes (φ = %.1f): %.4f → %.4f\n" subst.p.φ subst.m.mean_Il subst_sub.m.mean_Il
    @printf "An early subsidy raises late investment only when the two are complements: %s\n" (subsidy.m.mean_Il > base.m.mean_Il + 1e-6 && subst_sub.m.mean_Il < subst.m.mean_Il - 1e-6)
    @printf "An early subsidy raises mean human capital: %s (%.4f → %.4f)\n" subsidy.m.mean_h > base.m.mean_h + 1e-6 base.m.mean_h subsidy.m.mean_h
end
