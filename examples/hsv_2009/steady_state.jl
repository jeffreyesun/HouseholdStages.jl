#########################################################################
# Heathcote–Storesletten–Violante steady state — partial equilibrium    #
#########################################################################

# The interest rate is exogenous, so the outer loop is a single inner V/Λ solve. The check is
# partial insurance: across permanent states mean log consumption moves almost one for one with log
# disposable income, across transitory states it hardly moves. Deaths renew the population at rate
# `δ` only, so Λ contracts slowly and is solved to a tight tolerance; the grids are checked by the
# mass at the ends of the permanent grid and in the top of the wealth grid, and by var log
# disposable income against its value on an unbounded grid, `(1 − τ)²·(2·p_step·Δ²/δ + var ν)`.

include("model.jl")

using Printf

"Mass-weighted least-squares slope of `y` on `x`."
function weighted_slope(x, y, w)
    x̄, ȳ = sum(w .* x) / sum(w), sum(w .* y) / sum(w)
    return sum(w .* (x .- x̄) .* (y .- ȳ)) / sum(w .* (x .- x̄) .^ 2)
end

"""
Solve the block at `r` and report the pass-through of each wage component into log consumption,
measured against log disposable income across the stationary cross-section, and the variances of
log income and log consumption.
"""
function hsv_steady_state(p = hsv_params; r = 0.02, verbosity = 1)
    hh  = hsv_household(p)
    res = solve_steady_state_given_env!(hh, hsv_env(; r); lambda_tol = 1e-12)
    m   = res.moments

    permanent_mass = vec(sum(m.mass; dims = 2)) ./ sum(m.mass)
    top_wealth     = m.top_wealth
    var_logy_unbounded = (1 - p.τ)^2 * (2p.p_step * p.Δ^2 / p.δ + sum(p.p_ν .* p.ν_log .^ 2))

    conditional(x, dim) = vec(sum(x; dims = dim) ./ sum(m.mass; dims = dim))
    pass(dim) = weighted_slope(conditional(m.logy, dim), conditional(m.logc, dim), vec(sum(m.mass; dims = dim)))
    pass_permanent, pass_transitory = pass(2), pass(1)

    total     = sum(m.mass)
    var_logy  = m.logy² / total - (sum(m.logy) / total)^2
    var_logc  = m.logc² / total - (sum(m.logc) / total)^2

    if verbosity > 0
        @printf "HSV partial insurance (τ = %.2f, δ = %.3f, r = %.3f, β = %.2f)\n" p.τ p.δ r p.β
        @printf "  ΣΛ                            = %.6f\n" sum(res.Λ)
        @printf "  mean wealth                   = %.4f\n" m.mean_wealth
        @printf "  pass-through, permanent       = %.4f   (of log disposable income)\n" pass_permanent
        @printf "  pass-through, transitory      = %.4f\n" pass_transitory
        @printf "  of log wages, perm. / trans.  = %.4f / %.4f   (× (1 − τ))\n" (1 - p.τ) * pass_permanent (1 - p.τ) * pass_transitory
        @printf "  var log disposable income     = %.4f   (unbounded grid: %.4f)\n" var_logy var_logy_unbounded
        @printf "  var log consumption           = %.4f\n" var_logc
        @printf "  mass at each permanent end    = %.5f / %.5f\n" permanent_mass[1] permanent_mass[end]
        @printf "  mass above w_max/3 = %.0f      = %.2e\n" p.w_max / 3 top_wealth
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, moments = m, pass_permanent, pass_transitory, var_logy, var_logc,
              permanent_mass, top_wealth, history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the HSV partial-insurance steady state…")
    @time hsv_steady_state()
end
