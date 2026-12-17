##########################################################################
# Akcigit–Kerr steady state — entry set to hold the firm mass at one     #
##########################################################################

# The destruction rate μ is exogenous here; its general-equilibrium determination is the caller's.
# Values do not depend on entry and the stationary mass is proportional to it, so the outer loop
# solves once at unit entry and once at the entry that holds the mass of firms at one. The check is
# the paper's: the internal share of research rises with firm size.

include("model.jl")

using Printf

"""
Solve the two-margin research block with entry scaled so the mass of firms is one, and report by
size the two research probabilities and the internal share of research spending.
"""
function akcigit_kerr_steady_state(p = akcigit_kerr_params; verbosity = 1)
    firm  = akcigit_kerr_firm(p)
    pilot = solve_steady_state_given_env!(firm, (; entry = 1.0); lambda_tol = 1e-9, lambda_maxiter = 100_000)
    entry = 1 / pilot.moments.mass
    res   = solve_steady_state_given_env!(firm, (; entry); lambda_tol = 1e-9, lambda_maxiter = 100_000)
    m     = res.moments

    share          = m.firms ./ sum(m.firms)
    θ_I            = m.θ_internal ./ m.firms_in
    θ_E            = m.θ_external ./ m.firms_in
    internal_share = m.internal ./ (m.internal .+ m.external)
    sizes          = 1:6

    if verbosity > 0
        @printf "Akcigit–Kerr internal and external research (β = %.2f, μ = %.3f, c_I = %.1f, c_E = %.1f)\n" p.β p.μ p.c_I p.c_E
        @printf "  ΣΛ                              = %.6f\n" sum(res.Λ)
        @printf "  entry = exit rate               = %.4f\n" entry
        @printf "  mean lines / mean quality       = %.4f / %.4f\n" m.lines m.quality
        @printf "  size shares n = 1…6             = [%s]\n" join((@sprintf("%.4f", x) for x in share[sizes]), ", ")
        @printf "  internal probability, n = 1…6   = [%s]\n" join((@sprintf("%.4f", x) for x in θ_I[sizes]), ", ")
        @printf "  external probability, n = 1…6   = [%s]\n" join((@sprintf("%.4f", x) for x in θ_E[sizes]), ", ")
        @printf "  internal share of R&D, n = 1…6  = [%s]\n" join((@sprintf("%.4f", x) for x in internal_share[sizes]), ", ")
        @printf "  VFI iters = %d, Λ iters = %d\n" pilot.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, moments = m, entry, share, θ_I, θ_E, internal_share,
              history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Akcigit–Kerr steady state…")
    @time akcigit_kerr_steady_state()
end
