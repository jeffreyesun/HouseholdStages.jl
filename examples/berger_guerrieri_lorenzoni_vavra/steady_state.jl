#####################################################################
# Berger, Guerrieri, Lorenzoni and Vavra (2018) — the price response #
#####################################################################

# Two steady states and two transitions. The steady state at the initial house price q₀; the steady state at q₁ = (1 + Δ)q₀,
# whose value closes the price transition; and the transitions from the first steady state: an
# unexpected permanent rise in the price to q₁, and a one-off transfer at the unchanged price,
# which gives each tenure's marginal propensity to consume. The BGLV formula predicts the
# elasticity of aggregate consumption to the house price as Σ MPC·q₀·h / C, owners' MPCs weighted
# by the value of their houses.

include("model.jl")

using Printf

"Aggregate consumption and mass by tenure (renter, small, large), summed over cash on hand."
tenure_totals(m) = (C = vec(sum(m.C_by_tenure; dims = 1)), N = vec(sum(m.N_by_tenure; dims = 1)))

"Period-1 moments of a transition from `Λ_0` along `env_path`, closed by `V_T`."
first_period(hh, env_path, Λ_0, V_T) =
    solve_transition_given_env_path!(hh, env_path; Λ_0, V_T).moments_path[1]

"""
Solve both steady states and both transitions, and report the impact elasticity of aggregate
consumption to the house price against the BGLV benchmark Σ MPC·q₀·h / C, with the MPC by tenure.
"""
function bglv_steady_state(p = bglv_params; Δ = 0.05, transfer = 0.01, T = 40, verbosity = 1)
    hh  = bglv_household(p)
    q₀, q₁ = p.q, (1 + Δ) * p.q
    ss₀ = solve_steady_state_given_env!(hh, bglv_env(q₀, p))
    m₀  = ss₀.moments
    base = tenure_totals(m₀)
    ss₁ = solve_steady_state_given_env!(hh, bglv_env(q₁, p))

    price_path    = [t == 1 ? bglv_env(q₁, p; q_last = q₀) : bglv_env(q₁, p) for t in 1:T]
    transfer_path = [t == 1 ? bglv_env(q₀, p; transfer) : bglv_env(q₀, p) for t in 1:T]
    after_price    = first_period(hh, price_path, ss₀.Λ, ss₁.V)
    after_transfer = tenure_totals(first_period(hh, transfer_path, ss₀.Λ, ss₀.V))

    mpc          = (after_transfer.C .- base.C) ./ (transfer .* base.N)
    contribution = base.N .* mpc .* q₀ .* p.h_sizes ./ m₀.C           # each tenure's share of the benchmark
    elasticity   = (after_price.C / m₀.C - 1) / Δ

    if verbosity > 0
        @printf "BGLV (2018): β = %.2f, q₀ = %.2f, rent/price = %.3f, r = %.3f, r_m = %.3f, price rise Δ = %.0f%%\n" p.β q₀ p.rent_price p.r p.r_m 100Δ
        @printf "  ΣΛ                 = %.6f\n" sum(ss₀.Λ)
        @printf "  V finite           = %s\n" all(isfinite, ss₀.V)
        @printf "  ownership rate     = %.4f\n" m₀.own_rate
        @printf "  mean house size    = %.4f\n" m₀.mean_house
        @printf "  mean wealth        = %.4f\n" m₀.mean_wealth
        @printf "  aggregate C        = %.4f\n" m₀.C
        println("  tenure        share    MPC      house value   MPC·q₀·h·share / C")
        for (name, k) in (("renter", 1), ("small owner", 2), ("large owner", 3))
            @printf "  %-12s  %.3f    %.3f    %.2f          %.4f\n" name base.N[k] mpc[k] q₀ * p.h_sizes[k] contribution[k]
        end
        @printf "  impact elasticity of C to the house price = %.4f\n" elasticity
        @printf "  BGLV benchmark Σ MPC·q₀·h / C             = %.4f\n" sum(contribution)
    end
    return (; ss₀, ss₁, mpc, elasticity, benchmark = sum(contribution))
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the BGLV (2018) steady state and its house-price response…")
    @time bglv_steady_state()
end
