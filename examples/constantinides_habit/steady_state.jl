###############################################
# Constantinides internal habit — steady state #
###############################################

# Partial equilibrium (exogenous r): a single inner V/Λ solve. The point is the household block —
# a SINGLE savings choice that sets liquid wealth AND drives the internal habit stock — built from
# existing stages via the auxiliary-choice-axis pattern (see model.jl). Only the felicity differs
# from `examples/habit`: CRRA over the Constantinides surplus `c − γS`. No market to clear.

include("model.jl")

using Printf

"""
Verify the consumption-floor regularization is innocuous: over the stationary distribution, return the
minimum realised surplus `c − γS` and the mass share at or below the floor `c_floor`. The chosen
consumption comes from the seated `Choose` savings policy, and the cell weights from the moment paired
with the distribution entering `Choose` (income shock + receipt applied to the stationary law). A floor mass of
essentially zero confirms the floored (strict-`−∞`) region carries next to no equilibrium mass.
"""
function surplus_diagnostic(p, res)
    wgrid = collect(range(0.0, p.w_max; length = p.N_w))
    Sgrid = collect(range(0.0, p.S_max; length = p.N_S))
    pol   = wgrid[Int.(dropdims(res.policies.savings; dims = 4))]   # chosen savings b' per (wealth, habit, income) cell
    mass  = res.moments.choose_mass
    surplus = (reshape(wgrid, :, 1, 1) .- pol) .- p.γ .* reshape(Sgrid, 1, :, 1)
    minsurp = minimum(surplus[mass .> 1e-12])
    return (; minsurp, floor_mass_share = res.moments.floor_mass / sum(mass))
end

function constantinides_habit_steady_state(p = ConstantinidesHabitParams(); verbosity = 1)
    hh  = constantinides_habit_household(p)
    res = solve_steady_state_given_env!(hh, NamedTuple())
    m   = res.moments
    d   = surplus_diagnostic(p, res)
    if verbosity > 0
        @printf "Constantinides internal-habit steady state (β=%.2f, σ=%.1f, γ=%.2f, δ_S=%.2f)\n" p.β p.σ p.γ p.δ_S
        @printf "  mass(Λ)     = %.6f\n" sum(res.Λ)
        @printf "  mean wealth = %.4f\n" m.mean_wealth
        @printf "  mean habit  = %.4f\n" m.mean_habit
        @printf "  min surplus = %.4f  (floor c_floor = %.1e; mass at floor = %.2e)\n" d.minsurp p.c_floor d.floor_mass_share
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
    end
    return (; V = res.V, Λ = res.Λ, m.mean_wealth, m.mean_habit,
              min_surplus = d.minsurp, floor_mass_share = d.floor_mass_share, history = res.history)
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving Constantinides internal-habit steady state…")
    @time constantinides_habit_steady_state()
end
