######################################################
# Mortgage-refinancing steady state — partial eq.    #
######################################################

# Prices (the liquid return, the mortgage rate, the wage) are exogenous, so there
# is no market to clear: the outer loop is a single inner V/Λ fixed-point solve.
# The household block — one LTV-gated refi choice that sets the mortgage balance
# AND moves liquid by the principal change + fixed cost — is built from existing
# stages via the auxiliary-choice-axis pattern (see model.jl).

include("model.jl")

using Printf

"""
The refinancing rate `∫ 1{m' ≠ m} dΛ` — the mass that adjusts its mortgage balance this period
(cash-out or prepay): the block's `refi_mass` moment, paired at the start of `Pay`, over the block's
`total_mass`.
"""
refinancing_rate(m) = m.refi_mass / max(m.total_mass, eps())

"""
Solve the mortgage-refinancing steady state at the exogenous env and report mean wealth, mean mortgage
balance, and the refinancing rate. Returns the stationary `(V, Λ)` and the moments.
"""
function mortgage_steady_state(p = mortgage_params; verbosity = 1)
    hh  = mortgage_household(p)
    env = mortgage_env(p)
    res = solve_steady_state_given_env!(hh, env)
    m   = res.moments
    refi = refinancing_rate(m)

    if verbosity > 0
        @printf "Mortgage-refinancing steady state (β=%.2f, r_m=%.3f, κ=%.3f, θ_ltv=%.2f)\n" p.β p.r_m p.κ p.θ_ltv
        @printf "  mass(Λ)          = %.6f\n" sum(res.Λ)
        @printf "  mean wealth      = %.4f\n" m.mean_wealth
        @printf "  mean mortgage    = %.4f\n" m.mean_mortgage
        @printf "  refinancing rate = %.4f\n" refi
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, m.mean_wealth, m.mean_mortgage,
              refinancing_rate = refi, history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving mortgage-refinancing steady state…")
    @time mortgage_steady_state()
end
