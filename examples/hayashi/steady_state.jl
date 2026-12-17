##################################################
# Tobin's q with constant returns — steady state #
##################################################

# Partial equilibrium: one `solve_steady_state_given_env!` over the capital grid. The distribution
# starts from a hump over `k`; since every firm invests at `i/k = δ` and holds its capital, the
# stationary distribution is that hump, and its staying put is the check that the investment rate
# is the same at every `k`. See `model.jl`.

include("model.jl")

using Printf

"A hump-shaped initial distribution over the capital grid, summing to one."
function hump(k_grid; centre = 4.0, width = 1.5)
    w = exp.(-((k_grid .- centre) ./ width) .^ 2 ./ 2)
    return w ./ sum(w)
end

"Solve the Hayashi firm block and check average q = marginal q = `p_k + φ·i/k`, with `i/k` flat in `k`."
function hayashi_steady_state(p = hayashi_params; verbosity = 1)
    hh     = hayashi_firm(p)
    k_grid = getfield.(cell_array(end_layout(hh)), :k)
    Λ_init = hump(k_grid)

    res = solve_steady_state_given_env!(hh, hayashi_env(p); Λ_init = copy(Λ_init), vfi_tol = 1e-10)
    (; V, Λ, history) = res
    β = discount_factor(p)

    average_Q  = V ./ k_grid                               # cum-profit value per unit of capital
    marginal_Q = diff(V) ./ diff(k_grid)                   # slope of V on the grid
    q_avg, q_marg = β .* average_Q, β .* marginal_Q        # ex-dividend: value of installed capital
    x_implied  = (q_marg .- p.p_k) ./ p.φ                  # i/k read off the FOC at each k
    max_gap    = maximum(abs, q_avg[1:end-1] .- q_marg)
    Λ_moved    = maximum(abs, Λ .- Λ_init)

    if verbosity > 0
        @printf "Hayashi (1982): p_k = %.2f, φ = %.1f, δ = %.2f, r = %.3f, π = %.4f\n" p.p_k p.φ p.δ p.r hayashi_profit_rate(p)
        @printf "  grid: N_k = %d on [%.1f, %.1f]; VFI iters = %d, Λ iters = %d\n" p.N_k p.k_min p.k_max history.vfi_iters history.lambda_iters
        @printf "  ΣΛ (mass conserved)          = %.8f\n" sum(Λ)
        @printf "  mean k, mean profit          = %.4f, %.4f\n" res.moments.mean_k res.moments.mean_profit
        @printf "  average q  β·V/k   min/max   = %.6f / %.6f\n" extrema(q_avg)...
        @printf "  marginal q β·ΔV/Δk min/max   = %.6f / %.6f\n" extrema(q_marg)...
        @printf "  Tobin q  p_k + φ·δ           = %.6f\n" tobin_q(p, p.δ)
        @printf "  max |average − marginal q|   = %.2e\n" max_gap
        @printf "  i/k from the FOC  min/max    = %.6f / %.6f  (δ = %.2f, growth g = %.1e)\n" extrema(x_implied)... p.δ (sum(x_implied) / length(x_implied) - p.δ)
        @printf "  max |Λ − Λ_init| (k′ = k)    = %.2e\n" Λ_moved
    end
    return (; V, Λ, q_avg, q_marg, x_implied, max_gap, Λ_moved, history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Hayashi firm block…")
    @time hayashi_steady_state()
end
