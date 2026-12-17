#############################################################
# Merton steady state — partial equilibrium                  #
#############################################################

# Returns are exogenous, so the outer loop is a single inner V/Λ solve. The check is homotheticity:
# across the wealth levels investors occupy, the risky share and the ratio of consumption to wealth
# are flat, and the share sits near the Merton share.

include("model.jl")

using Printf

"Per-node mean of `x` over the nodes whose mass exceeds `tol`, inside `[lo, hi]` of the wealth grid."
function occupied_profile(x, mass, w_grid; lo, hi, tol = 1e-8)
    keep = (mass .> tol) .& (lo .<= w_grid .<= hi)
    return x[keep] ./ mass[keep], w_grid[keep]
end

"""
The consumption–wealth ratio of the discrete-time Merton problem at share `θ`, `1 − (β(1−δ)^σ·E[R^(1−σ)])^(1/σ)`,
with `R = R_f + θ(μ_x + σ_x Z)` and the expectation a sum over a fine grid of standard normal `Z`.
"""
function merton_consumption_ratio(θ, p)
    z = range(-6, 6; length = 2001)
    φ = exp.(-z .^ 2 ./ 2)
    R = p.R_f .+ θ .* (p.μ_x .+ p.σ_x .* z)
    return 1 - (p.β * (1 - p.δ)^p.σ * sum(φ .* R .^ (1 - p.σ)) / sum(φ))^(1 / p.σ)
end

"""
Solve the Merton block and report the risky share and the consumption–wealth ratio across the
occupied wealth nodes in `[0.1·w₀, w_max/4]`, away from the grid's ends.
"""
function merton_steady_state(p = merton_params; verbosity = 1)
    hh  = merton_household(p)
    res = solve_steady_state_given_env!(hh, (;))
    m   = res.moments
    w_grid = axis_grid(start_layout(hh), :wealth)
    lo, hi = 0.1 * p.w0, p.w_max / 4

    share, w_share = occupied_profile(m.share, m.held, w_grid; lo, hi)
    c_over_w, _    = occupied_profile(m.consumption ./ w_grid, m.mass, w_grid; lo, hi)

    if verbosity > 0
        @printf "Merton investor (σ = %.1f, R_f = %.2f, μ_x = %.3f, σ_x = %.2f, β = %.2f)\n" p.σ p.R_f p.μ_x p.σ_x p.β
        @printf "  ΣΛ                        = %.6f\n" sum(res.Λ)
        @printf "  mean wealth               = %.4f\n" m.mean_wealth
        @printf "  wealth nodes checked      = %d, on [%.2f, %.2f]\n" length(share) first(w_share) last(w_share)
        @printf "  risky share  min / max    = %.4f / %.4f\n" minimum(share) maximum(share)
        @printf "  Merton share μ/(σ·σ_x²)   = %.4f\n" merton_share(p)
        @printf "  c / wealth   min / max    = %.4f / %.4f\n" minimum(c_over_w) maximum(c_over_w)
        @printf "  c / wealth at that share  = %.4f   (discrete-time formula)\n" merton_consumption_ratio(sum(share) / length(share), p)
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, moments = m, share, c_over_w, history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Merton investor's steady state…")
    @time merton_steady_state()
end
