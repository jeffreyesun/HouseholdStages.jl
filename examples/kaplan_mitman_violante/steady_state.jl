#######################################################################
# Kaplan, Mitman and Violante (2020) — steady state, then boom and bust #
#######################################################################

# The steady state at the house price q₀ is one inner V/Λ solve. The boom and bust is the
# caller's: in the boom, households come to believe that prices will rise by a share g of q₀ a
# year for `belief_years` years and then stay put, and for `boom_years` years they do; the
# transition solver is handed that believed path, closed by the steady-state value at its final
# price. Then beliefs collapse: prices return to q₀ at once, in a second transition starting from
# the distribution the boom left. The headline numbers trace ownership, leverage, consumption and
# default through both.

include("model.jl")

using Printf

"Per-period statistics read off a moments named tuple."
period_stats(m) = (; m.own_rate, m.C, defaults = m.excluded_after - m.excluded_before,
                     ltv = m.mortgage_debt / max(m.housing_value, eps()))

"""
Solve the steady state at q₀, then the believed boom of `g·q₀` a year for `belief_years`, realised
for `boom_years`, and the surprise bust back to q₀, and print the paths.
"""
function kmv_steady_state(p = kmv_params; g = 0.075, belief_years = 8, boom_years = 4, bust_years = 6,
                          T = 40, verbosity = 1)
    hh  = kmv_household(p)
    q₀  = p.q
    believed = [q₀ * (1 + g * min(t, belief_years)) for t in 0:T]
    q₁  = believed[boom_years + 1]                                     # the price when beliefs collapse
    ss₀ = solve_steady_state_given_env!(hh, kmv_env(q₀))
    ss₁ = solve_steady_state_given_env!(hh, kmv_env(believed[end]))

    boom_tr  = solve_transition_given_env_path!(hh, [kmv_env(believed[t + 1]; q_last = believed[t]) for t in 1:T];
                                                Λ_0 = ss₀.Λ, V_T = ss₁.V)
    bust_tr  = solve_transition_given_env_path!(hh, [kmv_env(q₀; q_last = t == 1 ? q₁ : q₀) for t in 1:T];
                                                Λ_0 = boom_tr.Λ_path[boom_years + 1], V_T = ss₀.V)

    rows = vcat([(; year = 0, q = q₀, period_stats(ss₀.moments)...)],
                [(; year = t, q = believed[t + 1], period_stats(boom_tr.moments_path[t])...) for t in 1:boom_years],
                [(; year = boom_years + t, q = q₀, period_stats(bust_tr.moments_path[t])...) for t in 1:bust_years])

    if verbosity > 0
        @printf "Kaplan–Mitman–Violante (2020): β = %.2f, r = %.2f, r_m = %.2f, λ = %.2f, default penalty = %.2f\n" p.β p.r p.r_m p.λ p.default_penalty
        @printf "  ΣΛ (steady state) = %.6f\n" sum(ss₀.Λ)
        @printf "  V finite at owned and rented cells with mass = %s\n" all(isfinite, ss₀.V[ss₀.Λ .> 0])
        println("  year   price   ownership   LTV      consumption   defaults")
        for r in rows
            @printf "  %3d    %.3f   %.4f      %.4f   %.4f        %.5f\n" r.year r.q r.own_rate r.ltv r.C r.defaults
        end
        @printf "  ΣΛ after the bust = %.6f\n" sum(bust_tr.Λ_path[bust_years + 1])
    end
    return (; ss₀, ss₁, rows)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Kaplan–Mitman–Violante (2020) steady state and a belief-driven boom and bust…")
    @time kmv_steady_state()
end
