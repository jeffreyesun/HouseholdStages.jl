################################################################
# Lumpy / non-convex investment (Khan–Thomas 2008) — steady state #
################################################################
#
# Partial equilibrium (exogenous discount rate): one stationary V/Λ solve over the joint
# (k, z) state. The point to verify: the fixed cost produces a LUMPY adjustment policy —
# most firms sit in an inaction band (keep k' = k), a minority adjust in bursts — and a
# non-degenerate capital cross-section that rises in productivity z.

include("model.jl")

using Printf

"""
Solve the lumpy-investment stationary equilibrium and report: V finiteness, mass
conservation, mean capital / profit / z, the spread of the k-marginal, the
adjustment frequency (the `at_start` moment on the choice: the mass whose seated
target k'* differs from its origin k), and the monotonicity of mean capital in z.
"""
function lumpy_investment_steady_state(p = lumpy_investment_params; verbosity = 1)
    firm = lumpy_investment_firm(p)
    env  = lumpy_investment_env(p)

    res = solve_steady_state_given_env!(firm, env)
    (; V, Λ, history) = res

    m      = res.moments
    k_marg = m.mass_by_k
    z_marg = m.mass_by_z
    mean_k_by_z = m.k_by_z ./ max.(z_marg, eps())

    # The adjustment frequency is the choice stage's `at_start` moment: the mass reaching the
    # argmax — the post-shock, pre-investment population — whose seated target k'* ≠ k. The
    # block conserves mass, so that inflow is the block's `mass` moment.
    adj_freq = m.adjust / max(m.mass, eps())

    occupied = count(>(1e-10), k_marg)

    if verbosity > 0
        @printf "Lumpy investment, Khan–Thomas (α = %.2f, δ = %.2f, F = %.2f, r = %.3f)\n" p.α p.δ p.F p.r
        @printf "  grid: N_k = %d ∈ [%.1f, %.1f], N_z = %d\n" p.N_k p.k_min p.k_max p.N_z
        @printf "  VFI iters = %d, Λ iters = %d\n" history.vfi_iters history.lambda_iters
        @printf "  V finite everywhere   = %s\n" all(isfinite, V)
        @printf "  ΣΛ (mass conserved)   = %.8f\n" sum(Λ)
        @printf "  mean k                = %.4f\n" m.mean_k
        @printf "  mean profit (z·k^α)   = %.4f\n" m.mean_profit
        @printf "  k-marginal: %d / %d grid points carry mass\n" occupied p.N_k
        @printf "  adjustment frequency  = %.4f  (fraction of firms re-tuning k; rest sit in inaction band)\n" adj_freq
        @printf "  mean k by z           = [%s]\n" join((@sprintf("%.2f", x) for x in mean_k_by_z), ", ")
        @printf "  k rising in z         = %s\n" issorted(mean_k_by_z)
    end

    return (; V, Λ, m, k_marg, z_marg, mean_k_by_z, adj_freq, occupied, history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving lumpy-investment (Khan–Thomas) stationary equilibrium…")
    @time lumpy_investment_steady_state()
end
