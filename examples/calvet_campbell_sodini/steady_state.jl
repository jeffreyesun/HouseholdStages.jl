###############################################################################
# Calvet–Campbell–Sodini steady state — partial equilibrium                   #
###############################################################################

# Returns are exogenous, so the outer loop is a single inner V/Λ solve. The checks are the two facts
# the paper documents: households close only part of the gap to their target share each period, and
# the share they enter the period with moves with the return just realised.

include("model.jl")

using Printf

"""
Solve the partial-rebalancing block and report, weighting households by wealth, the rebalancing
probability, the share of the gap to the target closed in a period, and the mean drifted share and
target after a low and a high return.
"""
function ccs_steady_state(p = ccs_params; verbosity = 1)
    hh  = ccs_household(p)
    res = solve_steady_state_given_env!(hh, (;))
    m   = res.moments

    speed       = m.moved / m.gap_total               # share of the gap closed this period
    share_by_R  = m.share_in  ./ m.wealth_in
    target_by_R = m.target_in ./ m.wealth_in
    θ_mean      = m.θ_total / sum(m.wealth_in)
    mean_share  = m.share_w / m.mean_wealth
    share_sd    = sqrt(m.share²_w / m.mean_wealth - mean_share^2)

    if verbosity > 0
        @printf "Calvet–Campbell–Sodini partial rebalancing (σ = %.1f, κ = %.3f, R_f = %.2f, R = %s)\n" p.σ p.κ p.R_f string(p.R_risky)
        @printf "  ΣΛ                          = %.6f\n" sum(res.Λ)
        @printf "  mean wealth                 = %.4f\n" m.mean_wealth
        @printf "  mean rebalancing prob. θ*   = %.4f\n" θ_mean
        @printf "  share of the gap closed     = %.4f\n" speed
        @printf "  mean / sd of the risky share = %.4f / %.4f\n" mean_share share_sd
        @printf "  drifted share, low / high R = %.4f / %.4f\n" share_by_R[1] share_by_R[2]
        @printf "  target share,  low / high R = %.4f / %.4f\n" target_by_R[1] target_by_R[2]
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, moments = m, speed, θ_mean, mean_share, share_by_R, target_by_R, share_sd,
              history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Calvet–Campbell–Sodini partial-rebalancing steady state…")
    @time ccs_steady_state()
end
