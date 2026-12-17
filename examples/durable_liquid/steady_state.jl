####################################################
# Durable + liquid (S,s) steady state — partial eq. #
####################################################

# Returns and the wage are exogenous, so there is no market to clear: the "outer
# loop" is a single inner V/Λ fixed-point solve. The household block — one durable
# choice that sets the durable axis AND debits liquid by the down-payment — is built
# from existing stages via the auxiliary-choice-axis pattern (see model.jl).

include("model.jl")

using Printf

"""
Solve the durable+liquid (S,s) steady state at the exogenous env and report mean liquid, mean durable,
and the adjustment rate: the `debit` leaf's `adjust_mass` over `mass_pre`, both paired with the
measure entering the durable choice, where the chosen `:durable_choice` and the pre-choice
`:durable` stock are both live. Returns the stationary `(V, Λ)` and the moments.
"""
function durable_liquid_steady_state(p = durable_liquid_params; verbosity = 1)
    hh  = durable_liquid_household(p)
    env = durable_liquid_env(p)
    res = solve_steady_state_given_env!(hh, env)
    m   = res.moments
    adj = m.adjust_mass / m.mass_pre

    if verbosity > 0
        @printf "Durable+liquid (S,s) steady state (β=%.2f, σ=%.1f, F=%.2f, p=%.2f, θ=%.2f)\n" p.β p.σ p.F p.p p.θ
        @printf "  mass(Λ)         = %.6f\n" sum(res.Λ)
        @printf "  mean liquid     = %.4f\n" m.mean_liquid
        @printf "  mean durable    = %.4f\n" m.mean_durable
        @printf "  adjustment rate = %.4f\n" adj
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, m.mean_liquid, m.mean_durable,
              adjustment_rate = adj, history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving durable+liquid (S,s) steady state…")
    @time durable_liquid_steady_state()
end
