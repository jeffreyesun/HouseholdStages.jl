#############################################################
# Samuelson steady state — a stationary cross-section of ages #
#############################################################

# Returns are exogenous, so the outer loop is a single inner V/Λ solve: the value function reaches
# its fixed point after `N` sweeps, one per age, and the cross-section holds one cohort per age. The
# check is Samuelson's: the risky share does not change with age, while the share of wealth
# consumed rises to one at the last age.

include("model.jl")

using Printf

"Per age, the mean of `x` per unit of `mass` and its minimum and maximum across the wealth nodes with mass above `tol`."
function age_profile(x, mass; tol = 1e-8)
    ratio = ifelse.(mass .> tol, x ./ max.(mass, tol), NaN)
    range_at(a) = extrema(filter(!isnan, ratio[:, a]))
    return (; mean = vec(sum(x; dims = 1) ./ sum(mass; dims = 1)),
              lo = first.(range_at.(axes(ratio, 2))), hi = last.(range_at.(axes(ratio, 2))))
end

"""
The share of cash on hand consumed at each age in the discrete-time problem at risky share `θ`:
`k_N = 1` and `k_a = 1/(1 + (D·k_{a+1}^(−σ))^(1/σ))`, with `D = β·E[R^(1−σ)]`, `R = R_f + θ(μ_x + σ_x Z)`
and the expectation a sum over a fine grid of standard normal `Z`.
"""
function samuelson_consumption_ratios(θ, p)
    z = range(-6, 6; length = 2001)
    φ = exp.(-z .^ 2 ./ 2)
    D = p.β * sum(φ .* (p.R_f .+ θ .* (p.μ_x .+ p.σ_x .* z)) .^ (1 - p.σ)) / sum(φ)
    k = ones(p.N)
    for a in p.N-1:-1:1
        k[a] = 1 / (1 + (D * k[a + 1]^(-p.σ))^(1 / p.σ))
    end
    return k
end

"""
Solve the finite-life block and report, by age, the risky share (its mass-weighted mean and its range
across the occupied wealth nodes) and the share of cash on hand consumed, beside the share the
discrete-time formula gives.
"""
function samuelson_steady_state(p = samuelson_params; verbosity = 1)
    hh  = samuelson_household(p)
    res = solve_steady_state_given_env!(hh, (;))
    m   = res.moments

    share   = age_profile(m.share, m.held)
    c_w     = 1 .- m.saved ./ m.cash
    working = 1:p.N-1                                      # at the last age nothing is saved, so no share is chosen
    theory  = samuelson_consumption_ratios(share.mean[1], p)

    if verbosity > 0
        @printf "Samuelson investor (N = %d, σ = %.1f, R_f = %.2f, μ_x = %.3f, σ_x = %.2f, β = %.2f)\n" p.N p.σ p.R_f p.μ_x p.σ_x p.β
        @printf "  ΣΛ                               = %.6f   (%.4f per age)\n" sum(res.Λ) sum(res.Λ) / p.N
        @printf "  risky share, ages 1–%d, min / max = %.4f / %.4f   (Merton μ/(σ·σ_x²) = %.4f)\n" p.N - 1 minimum(share.lo[working]) maximum(share.hi[working]) p.μ_x / (p.σ * p.σ_x^2)
        @printf "  age   share (min–max across wealth)   c / cash (formula)   mean wealth\n"
        for a in (1, 5, 10, 15, p.N - 2, p.N - 1, p.N)
            @printf "  %3d   %.4f (%.4f–%.4f)          %.4f (%.4f)      %.4f\n" a share.mean[a] share.lo[a] share.hi[a] c_w[a] theory[a] m.mean_wealth[a] * p.N
        end
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, moments = m, share, c_w, theory, history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Samuelson finite-life investor…")
    @time samuelson_steady_state()
end
