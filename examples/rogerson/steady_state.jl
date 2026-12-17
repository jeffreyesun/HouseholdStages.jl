##########################################################################
# Rogerson (1988) — steady states at two wages and incomes, and a temporary wage rise #
##########################################################################

# Prices are exogenous, so each steady state is one inner V/Λ solve. The family is solved at two
# wages and two levels of nonlabor income. With log utility the first-order condition for the
# employment rate, w·n̄/c = B, pins consumption at w·n̄/B whatever the family's other income: a
# change in nonlabor income is absorbed entirely by employment, ∂θ/∂T = −1/(w·n̄). Hours carry no
# curvature of their own, so a wage rise lasting one period, saved rather than spent, moves
# employment far more than a permanent one: the infinite intertemporal elasticity of the paper.

include("model.jl")

using Printf

"Solve the family block at `p` and return employment, consumption per member and mean wealth."
function rogerson_solve(p)
    hh  = rogerson_household(p)
    res = solve_steady_state_given_env!(hh, rogerson_env(p))
    m   = res.moments
    return (; res.V, mass = sum(res.Λ), m.employment_rate, m.consumption, m.mean_wealth)
end

"Solve the family at each (w, T) in `cases` and print employment and consumption against w·n̄/B."
function rogerson_steady_state(p = rogerson_params; cases = ((1.0, 0.0), (1.0, 0.2), (1.2, 0.0), (1.2, 0.2)),
                               verbosity = 1)
    rows = [(; w, T, rogerson_solve(reparam(p; w, T))...) for (w, T) in cases]
    if verbosity > 0
        @printf "Rogerson (1988): β = %.2f, r = %.2f, n̄ = %.1f, B = %.1f, log utility, %d employment rates\n" p.β p.r p.n̄ p.B length(p.θ_grid)
        println("   w     T     employment  consumption  w·n̄/B    mean wealth  ΣΛ")
        for r in rows
            @printf "  %.1f   %.1f     %.4f      %.4f      %.4f    %.4f       %.6f\n" r.w r.T r.employment_rate r.consumption r.w * p.n̄ / p.B r.mean_wealth r.mass
        end
        @printf "  V finite = %s\n" all(r -> all(isfinite, r.V), rows)
        for w in unique(first.(cases))
            lo, hi = filter(r -> r.w == w, rows)
            @printf "  at w = %.1f: ∂employment/∂T = %+.3f (−1/(w·n̄) = %+.3f), ∂consumption/∂T = %+.3f\n" w (hi.employment_rate - lo.employment_rate) / (hi.T - lo.T) -1 / (w * p.n̄) (hi.consumption - lo.consumption) / (hi.T - lo.T)
        end
    end
    return rows
end

"""
Employment along the path after the wage rises by each factor in `bumps` for one period only,
starting from the steady state at `p` and returning to it after `T` periods.
"""
function rogerson_temporary_wage(p = rogerson_params; bumps = (1.01, 1.03, 1.05, 1.2), T = 30, verbosity = 1)
    hh = rogerson_household(p)
    ss = solve_steady_state_given_env!(hh, rogerson_env(p))
    θ_ss = ss.moments.employment_rate
    rows = map(bumps) do bump
        env_path = [rogerson_env(reparam(p; w = t == 1 ? bump * p.w : p.w)) for t in 1:T]
        path = solve_transition_given_env_path!(hh, env_path; Λ_0 = copy(ss.Λ), V_T = copy(ss.V))
        (; bump, θ = getproperty.(path.moments_path, :employment_rate), mass = sum(path.Λ_path[end]))
    end
    if verbosity > 0
        @printf "Wage %.1f·(1 + x) in period 1 only, from the steady state (employment %.4f); saving pays only above x = 1/(β(1+r)) − 1 = %.4f\n" p.w θ_ss 1 / (p.β * (1 + p.r)) - 1
        println("   x      employment t=1   t=2      t=3      Δlog θ_1 / Δlog w   ΣΛ_T")
        for r in rows
            @printf "  %.2f     %.4f         %.4f   %.4f     %6.2f              %.6f\n" r.bump - 1 r.θ[1] r.θ[2] r.θ[3] log(r.θ[1] / θ_ss) / log(r.bump) r.mass
        end
    end
    return rows
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Rogerson (1988) family with employment lotteries…")
    @time rogerson_steady_state()
    @time rogerson_temporary_wage()
end
