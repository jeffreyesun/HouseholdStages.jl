###################################################################
# Hopenhayn and Rogerson (1993) — general equilibrium by tax       #
###################################################################

# The outer loop closes the model as Hopenhayn and Rogerson do. Free entry pins the wage: the wage
# rises until an entrant's expected value equals the entry cost c_e, each guess one inner V/Λ solve
# of the firm block. The household, with utility log C − A·N (indivisible labour), pins the entrant
# mass: its first-order condition sets C = w/A, and C must equal output less the fixed and entry
# costs (the firing tax is rebated lump sum). The firm block is linear in the entrant mass, so it is
# solved once per wage for one entrant and every aggregate scales with the mass M that clears the
# goods market. A is set so that employment is 0.6 without the tax and held fixed across taxes.

include("model.jl")

using Printf

"Solve the firm block at the parameters' wage and read off the steady-state statistics per entrant."
function hopenhayn_rogerson_solve(p)
    firm = hopenhayn_rogerson_firm(p)
    res  = solve_steady_state_given_env!(firm, hopenhayn_rogerson_env(p))
    m    = res.moments
    exits = m.mass_before_exit - m.mass_after_exit
    return (; res.V, res.Λ, m, exits,
              entrant_value = entrant_value(res.V, p),
              firms         = m.mass_before_exit,
              employment    = m.emp_before_exit,
              emp_per_firm  = m.emp_before_exit / m.mass_before_exit,
              reallocation  = (m.jobs_created + m.jobs_destroyed +
                               m.emp_before_exit - m.emp_after_exit) / m.emp_before_exit,
              keep_share    = m.keep_mass / m.incumbent_mass,
              exit_rate     = exits / m.mass_before_exit,
              z_exiters     = (m.z_before_exit - m.z_after_exit) / exits,
              z_firms       = m.z_before_exit / m.mass_before_exit)
end

"Free entry: bisect on the wage until the entrant's expected value equals `c_e`."
function free_entry_wage(p; c_e, w_lo = 0.5, w_hi = 2.0, tol = 1e-4)
    while w_hi - w_lo > tol
        w = (w_lo + w_hi) / 2
        excess = hopenhayn_rogerson_solve(reparam(p; w)).entrant_value - c_e
        excess > 0 ? (w_lo = w) : (w_hi = w)
    end
    w = (w_lo + w_hi) / 2
    return w, hopenhayn_rogerson_solve(reparam(p; w))
end

"Consumption per entrant: output less the fixed costs of the firms and the entry cost."
net_output(s, p, c_e) = s.m.output - p.c_f * s.firms - c_e

"The labour-supply weight A at which employment is `N` in the steady state `s` at wage `w`."
labour_weight(w, s, p, c_e, N) = w * s.employment / (N * net_output(s, p, c_e))

"Household closure: the entrant mass that clears the goods market at C = w/A, and the aggregates."
function household_closure(w, s, p, c_e, A)
    C = w / A
    M = C / net_output(s, p, c_e)
    N = M * s.employment
    return (; M, C, N, Y = M * s.m.output, firms = M * s.firms, U = log(C) - A * N)
end

"Solve the general-equilibrium steady state at each firing tax in `taxes` and print the comparison."
function hopenhayn_rogerson_steady_state(p = hopenhayn_rogerson_params; c_e = 1.0, taxes = (0.0, 1.0),
                                         N_target = 0.6, verbosity = 1)
    firm_side = map(τ -> (τ, free_entry_wage(reparam(p; τ); c_e)...), taxes)
    _, w₀, s₀ = first(firm_side)
    A = labour_weight(w₀, s₀, p, c_e, N_target)
    results = map(firm_side) do (τ, w, s)
        (; τ, w, s..., ge = household_closure(w, s, p, c_e, A))
    end
    U₀ = first(results).ge.U
    if verbosity > 0
        @printf "Hopenhayn–Rogerson (1993): θ = %.2f, c_f = %.2f, c_e = %.2f, r = %.2f, A = %.4f\n" p.θ p.c_f c_e p.r A
        for s in results
            @printf "  firing tax τ = %.2f (in wages per worker fired)\n" s.τ
            @printf "    free-entry wage        = %.4f (entrant value − c_e = %+.1e)\n" s.w s.entrant_value - c_e
            @printf "    exits per entrant      = %.4f\n" s.exits
            @printf "    employment per firm    = %.4f\n" s.emp_per_firm
            @printf "    job reallocation rate  = %.4f\n" s.reallocation
            @printf "    incumbents keeping n   = %.4f\n" s.keep_share
            @printf "    exit rate              = %.4f\n" s.exit_rate
            @printf "    mean z, exiters / all  = %.4f / %.4f\n" s.z_exiters s.z_firms
            @printf "    entrant mass M         = %.4f\n" s.ge.M
            @printf "    firms                  = %.4f\n" s.ge.firms
            @printf "    employment N           = %.4f\n" s.ge.N
            @printf "    output Y               = %.4f\n" s.ge.Y
            @printf "    consumption C          = %.4f\n" s.ge.C
            @printf "    welfare vs τ = 0       = %+.2f%% of consumption\n" 100 * (exp(s.ge.U - U₀) - 1)
            @printf "    V finite               = %s\n" all(isfinite, s.V)
        end
    end
    return results
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Hopenhayn–Rogerson (1993) steady state without and with a firing tax…")
    @time hopenhayn_rogerson_steady_state()
end
