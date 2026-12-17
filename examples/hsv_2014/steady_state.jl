#####################################################################
# Heathcote, Storesletten and Violante (2014) — stationary cross-section #
#####################################################################

# Prices are exogenous, so the steady state is one inner V/Λ solve. The headline numbers are the
# cross-sectional responses to the two wage components: across the permanent component α, how log
# consumption and log hours move (the paper's predictions under log utility: one for one, and not
# at all); across the insurable component ε, hours move with the Frisch elasticity φ and
# consumption not at all.

include("model.jl")

using Printf

"Mass-weighted least-squares slope of `y` on `x`."
function weighted_slope(x, y, weight)
    x̄, ȳ = sum(weight .* x) / sum(weight), sum(weight .* y) / sum(weight)
    return sum(weight .* (x .- x̄) .* (y .- ȳ)) / sum(weight .* (x .- x̄) .^ 2)
end

"Solve the HSV steady state and report the responses of consumption and hours to each wage component."
function hsv_steady_state(p = hsv_params; verbosity = 1)
    hh  = hsv_household(p)
    res = solve_steady_state_given_env!(hh, hsv_env(p))
    m   = res.moments

    α      = α_grid(p)
    weight = m.mass_by_α
    keep   = weight .> 1e-6
    log_c  = log.(m.C_by_α[keep] ./ weight[keep])
    log_H  = log.(m.H_by_α[keep] ./ weight[keep])
    c_slope = weighted_slope(α[keep], log_c, weight[keep])
    H_slope = weighted_slope(α[keep], log_H, weight[keep])
    mean_H  = sum(m.H_by_α) / sum(weight)

    if verbosity > 0
        @printf "HSV (2014): β = %.2f, r = %.2f, δ = %.2f, φ = %.2f, σ²_α = %.4f, var ε = %.3f, log utility\n" p.β p.r p.δ p.φ p.σ²_α sum(p.π_ε .* p.ε_grid .^ 2)
        @printf "  ΣΛ                      = %.6f\n" sum(res.Λ)
        @printf "  V finite                = %s\n" all(isfinite, res.V)
        @printf "  var α (cross-section)   = %.4f   (σ²_α(1−δ)/δ = %.4f)\n" m.var_α / m.pop p.σ²_α * (1 - p.δ) / p.δ
        @printf "  mean wealth             = %.4f\n" m.mean_wealth / m.pop
        @printf "  mean hours level H      = %.4f\n" mean_H
        @printf "  ∂ log c / ∂α            = %.4f\n" c_slope
        @printf "  ∂ log H / ∂α            = %.4f\n" H_slope
        println("  hours by insurable draw at the mean level, h(ε) = H·e^{φε}; consumption does not depend on ε:")
        for ε in p.ε_grid
            @printf "    ε = %+.2f  →  h = %.4f\n" ε mean_H * exp(p.φ * ε)
        end
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, c_slope, H_slope, mean_H)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the HSV (2014) perpetual-youth steady state…")
    @time hsv_steady_state()
end
