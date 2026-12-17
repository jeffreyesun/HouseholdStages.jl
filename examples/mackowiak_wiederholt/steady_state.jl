####################################################################
# Single-margin MW steady state — partial equilibrium               #
####################################################################

# Returns are exogenous, so there is no market to clear: the outer loop is a
# single inner V/Λ fixed-point solve at the given env. The whole point is that
# the household block is library stages only — the attention leaf is a
# `MeanPreservingSpreadStage`, no bespoke household stage. See `model.jl`. The report
# shows the MW single-margin attention policy θ*(x) by wealth, its rise with the
# information cost λ, and the wealth the borrowing constraint's floor adds.

include("model.jl")

using Printf

"""
Solve the single-margin MW household steady state at the given returns/wage and
information cost, and report wealth, the wealth the borrowing constraint's floor
adds to what households chose to save, and the seated attention policy θ*(x).
Returns the stationary `(V, Λ)`, the `mean_wealth` moment, the floor's addition,
and poor-vs-rich and population summaries of the attention dispersion θ*.
"""
function mw_steady_state(p = mw_params; r = p.r, w = p.w, λ = p.λ, verbosity = 1)
    hh  = mw_household(p)
    env = (; r, w, λ)
    res = solve_steady_state_given_env!(hh, env)
    m   = res.moments
    floor_subsidy = m.mean_wealth - m.intended_wealth

    θ = res.policies.θstar                         # θ*(x) over (wealth, income, z)
    θ_lo, θ_hi, θ_mean = minimum(θ), maximum(θ), sum(θ) / length(θ)

    # Attention by wealth: the poorest vs the richest tenth of the grid.
    poor = 1:max(1, p.N_w ÷ 10)
    rich = round(Int, 0.9 * p.N_w):p.N_w
    θ_poor = sum(@view θ[poor, :, :]) / length(@view θ[poor, :, :])
    θ_rich = sum(@view θ[rich, :, :]) / length(@view θ[rich, :, :])

    if verbosity > 0
        @printf "Single-margin MW steady state (r = %.3f, w = %.2f, σ = %.1f, λ = %.0e)\n" r w p.σ λ
        @printf "  mass(Λ)             = %.6f\n"     sum(res.Λ)
        @printf "  mean wealth         = %.4f, of which the floor adds %.4f\n" m.mean_wealth floor_subsidy
        @printf "  dispersion θ*       = [%.3f, %.3f], cell-mean %.3f\n" θ_lo θ_hi θ_mean
        @printf "  θ* by wealth        : poorest tenth of the grid %.3f, richest tenth %.3f\n" θ_poor θ_rich
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, mean_wealth = m.mean_wealth, floor_subsidy,
              dispersion = θ, θ_mean, θ_poor, θ_rich, history = res.history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving single-margin Maćkowiak–Wiederholt steady state…")
    @time res = mw_steady_state()

    # The RI comparative static: the chosen dispersion rises with the information
    # cost λ (precision is dearer ⇒ less of it bought).
    println("\nComparative static — mean chosen dispersion vs. information cost λ:")
    for λ in (1e-5, 1e-4, 1e-3, 1e-2)
        r = mw_steady_state(; λ, verbosity = 0)
        @printf "  λ = %.0e  →  mean θ* = %.3f (poorest tenth %.3f, richest tenth %.3f), floor adds %.4f\n" λ r.θ_mean r.θ_poor r.θ_rich r.floor_subsidy
    end
end
