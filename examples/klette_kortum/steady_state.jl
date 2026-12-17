##########################################################################
# Klette–Kortum steady state — entry set to hold the firm mass at one    #
##########################################################################

# The destruction rate μ is exogenous here; in the paper's general equilibrium it is the aggregate
# innovation rate, which free entry pins, and that is the caller's. Values do not depend on entry and
# the stationary mass is proportional to it, so the outer loop solves once at unit entry and once at
# the entry that holds the mass of firms at one. In the stationary state lines created by incumbents
# and entrants equal lines destroyed, so μ is the economy's innovation rate per line exposed to it.

include("model.jl")

using Printf

"""
Solve the firm block with entry scaled so the mass of firms is one, and report the size distribution
beside the logarithmic law of the paper's continuous-time model, the innovation probability per line
by size, and the balance of lines created and destroyed.
"""
function klette_kortum_steady_state(p = klette_kortum_params; verbosity = 1)
    firm  = klette_kortum_firm(p)
    pilot = solve_steady_state_given_env!(firm, (; entry = 1.0); lambda_tol = 1e-10)
    entry = 1 / sum(pilot.moments.firms)
    res   = solve_steady_state_given_env!(firm, (; entry); lambda_tol = 1e-10)
    m     = res.moments

    share         = m.firms ./ sum(m.firms)
    per_line      = m.innovations ./ m.firms_in ./ collect(1:p.N_max)
    x             = per_line[1] / p.μ                            # innovation over destruction, per line
    logarithmic   = [x^n / n for n in 1:p.N_max] ./ -log(1 - x)     # Klette–Kortum's continuous-time size distribution
    created       = sum(m.innovations) + entry
    destroyed     = p.μ * (m.lines + sum(m.innovations))       # destruction strikes after research

    if verbosity > 0
        @printf "Klette–Kortum firm dynamics (β = %.2f, μ = %.3f, c = %.0f)\n" p.β p.μ p.c
        @printf "  ΣΛ                           = %.6f\n" sum(res.Λ)
        @printf "  entry = exit rate            = %.4f\n" entry
        @printf "  mean lines per firm          = %.4f\n" m.lines
        @printf "  size shares n = 1…6          = [%s]\n" join((@sprintf("%.4f", x) for x in share[1:6]), ", ")
        @printf "  logarithmic law, n = 1…6     = [%s]\n" join((@sprintf("%.4f", x) for x in logarithmic[1:6]), ", ")
        @printf "  share above n = %d            = %.2e\n" p.N_max - 5 sum(share[p.N_max-4:end])
        @printf "  innovation per line, n = 1…6 = [%s]\n" join((@sprintf("%.4f", x) for x in per_line[1:6]), ", ")
        @printf "  lines created / destroyed    = %.5f / %.5f\n" created destroyed
        @printf "  VFI iters = %d, Λ iters = %d\n" pilot.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, moments = m, entry, share, logarithmic, per_line, created, destroyed,
              history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Klette–Kortum steady state…")
    @time klette_kortum_steady_state()
end
