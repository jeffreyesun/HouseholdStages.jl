###########################################################################
# Hopenhayn and Nicolini (1997) — the optimal contract and the worker     #
###########################################################################

# The agency's problem is the caller's. It delivers a promised utility V to an unemployed
# worker at least cost, choosing this week's effort a (which it cannot see), consumption c, and
# continuation values U after another week of search and E after a job:
#
#     C(V) = min c + β·[ (1 − p(a))·C(U) + p(a)·W(E) ],    W(E) = (u⁻¹((1 − β)·E) − w)/(1 − β),
#     s.t.  V = u(c) − a + β·[ p(a)·E + (1 − p(a))·U ]      (promise keeping),
#           β·p′(a)·(E − U) = 1                            (incentive compatibility).
#
# W(E) is the cost of a job at a permanent tax, the paper's instrument; without it E is fixed at
# u(w)/(1 − β), the Shavell–Weiss problem. Incentive compatibility pins E − U from a, and
# promise keeping pins c, so the agency chooses (a, U), or a alone without the tax. The driver
# solves C by value iteration on a grid in V, walks the optimal contract forward from the value
# the benchmark system delivers, and hands the contract to the worker block, which chooses its
# own effort. The block reproducing the agency's effort, value and cost is the check that the
# contract is incentive compatible.

include("model.jl")

using Printf


# The agency's recursion #
#------------------------#

"The minimiser of a unimodal `f` on `[lo, hi]` and its value, by golden-section search."
function golden_min(f, lo, hi; n=40)
    g = (sqrt(5) - 1) / 2
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = f(x1), f(x2)
    for _ in 1:n
        if f1 < f2
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo); f1 = f(x1)
        else
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo); f2 = f(x2)
        end
    end
    x = (lo + hi) / 2
    return (x, f(x))
end

"The minimiser of `f` over `[lo, hi]`: the best of a coarse scan, refined by golden section."
function scan_min(f, lo, hi; n_scan=24)
    xs = range(lo, hi, n_scan)
    k  = argmin(f.(xs))
    return golden_min(f, xs[max(k - 1, 1)], xs[min(k + 1, n_scan)])
end

"""
`C` between the nodes of the uniform grid `Vs` by a Catmull–Rom cubic, linear in the end segments
and beyond the grid. A smooth `C` keeps the consumption its slope pins from moving in steps.
"""
function interp_cost(C, Vs, V)
    n = length(C)
    x = (V - first(Vs)) / step(Vs) + 1
    i = clamp(floor(Int, x), 1, n - 1)
    t = x - i
    (i == 1 || i == n - 1 || t < 0 || t > 1) && return C[i] + t * (C[i + 1] - C[i])
    c0, c1, c2, c3 = C[i - 1], C[i], C[i + 1], C[i + 2]
    return c1 + t * ((c2 - c0) + t * ((2c0 - 5c1 + 4c2 - c3) + t * (3c1 - c0 - 3c2 + c3))) / 2
end

"The cost `W(E)` of a job promising `E`, net of the wage it earns."
job_cost(E, p) = (felicity_inverse((1 - p.β) * E, p) - p.w) / (1 - p.β)

"""
The terms that deliver `V` at effort `a` and continuation `U`: the job value `E` that incentive
compatibility requires (or the untaxed one without the tax), consumption from promise keeping,
and their cost under `C`. Infeasible terms, those needing negative consumption, cost `Inf`.
"""
function contract_terms(V, a, U, C, Vs, p, r; taxes)
    prob = 1 - exp(-r * a)
    E    = taxes ? U + exp(r * a) / (r * p.β) : untaxed_job_value(p)
    uc   = V + a - p.β * (prob * E + (1 - prob) * U)
    cost = uc < 0 ? Inf : felicity_inverse(uc, p) + p.β * ((1 - prob) * interp_cost(C, Vs, U) + prob * job_cost(E, p))
    return (; a, U, E, prob, c = felicity_inverse(uc, p), cost)
end

"""
The agency's best terms at `V`. With the tax it chooses `a` and, inside, `U ∈ [Vs[1], V]` (the
paper's continuation falls over a spell); without it `U = u(w)/(1 − β) − exp(r·a)/(r·β)` follows
from `a`.
"""
function best_terms(V, C, Vs, p, r; taxes, a_max=3000.0)
    terms(a, U) = contract_terms(V, a, U, C, Vs, p, r; taxes)
    U_of(a) = taxes ? golden_min(U -> terms(a, U).cost, first(Vs), V)[1] :
                      untaxed_job_value(p) - exp(r * a) / (r * p.β)
    a, _ = scan_min(a -> terms(a, U_of(a)).cost, 0.0, a_max)
    return terms(a, U_of(a))
end

"""
The stationary contract at `V`: the same terms every week of the spell, `U = V`, at its best
effort with the tax, at the effort `E − V` pins without it. It is feasible and incentive
compatible, so its cost bounds `C` above; it also closes a contract on a finite spell clock.
"""
function stationary_terms(V, p, r; taxes)
    function terms(a)
        prob = 1 - exp(-r * a)
        E    = taxes ? V + exp(r * a) / (r * p.β) : untaxed_job_value(p)
        uc   = V * (1 - p.β * (1 - prob)) + a - p.β * prob * E
        cost = uc < 0 ? Inf : (felicity_inverse(uc, p) + p.β * prob * job_cost(E, p)) / (1 - p.β * (1 - prob))
        return (; a, U = V, E, prob, c = felicity_inverse(uc, p), cost)
    end
    taxes && return terms(scan_min(a -> terms(a).cost, 0.0, 3000.0)[1])
    return terms(max(0.0, log(r * p.β * (untaxed_job_value(p) - V)) / r))
end

"""
Solve the agency's cost function `C(V)` on a grid in promised utility, with or without the tax
after reemployment. Value iteration, each improvement followed by evaluation sweeps at fixed
terms; without the tax the grid starts at the autarky value, which the agency cannot go below.
"""
function solve_agency(p = hopenhayn_nicolini_params; taxes=true, tol=1e-5, maxiter=200, n_eval=100)
    (; r, V_aut) = autarky(p)
    Vs = range(taxes ? V_aut - p.V_below : V_aut, V_aut + p.V_above, p.N_V)
    C  = [stationary_terms(V, p, r; taxes).cost for V in Vs]

    for _ in 1:maxiter
        # Improve the terms at every node
        terms = [best_terms(V, C, Vs, p, r; taxes) for V in Vs]
        err = maximum(abs.(getfield.(terms, :cost) .- C))

        # Evaluate them
        C = getfield.(terms, :cost)
        for _ in 1:n_eval
            C = [contract_terms(V, t.a, t.U, C, Vs, p, r; taxes).cost for (V, t) in zip(Vs, terms)]
        end
        err < tol && return (; Vs, C, r, taxes)
    end
    error("solve_agency: no convergence")
end

"""
Walk the optimal contract forward from `V0` over the spell clock: each week's benefit, the tax on
a job found that week, the job-finding probability the agency asks for, and the value it
promises. The clock's last week absorbs, so from there the contract turns stationary at the value
promised for it, which keeps it incentive compatible. `C0` is the agency's cost `C(V0)`.
"""
function optimal_contract(agency, V0, p = hopenhayn_nicolini_params)
    (; Vs, C, r, taxes) = agency
    V, path = V0, []
    for d in 1:p.N_spell
        t = d < p.N_spell ? best_terms(V, C, Vs, p, r; taxes) : stationary_terms(V, p, r; taxes)
        push!(path, (; V, t.c, τ = p.w - felicity_inverse((1 - p.β) * t.E, p), t.prob))
        V = t.U
    end
    C0 = best_terms(V0, C, Vs, p, r; taxes).cost
    return (; b = getfield.(path, :c), τ = getfield.(path, :τ), prob = getfield.(path, :prob),
              V = getfield.(path, :V), C0)
end


# The worker under a contract #
#-----------------------------#

"Expected weeks of unemployment from the job-finding probabilities by week, the last absorbing."
function expected_duration(p_find)
    S = cumprod([1.0; 1 .- p_find[1:end-1]])           # still unemployed at the start of week d
    return sum(S) + S[end] * (1 - p_find[end]) / p_find[end]
end

"""
Solve the worker block under contract `env`: the value of a newly unemployed worker, its
job-finding probability by week, the expected spell, and the contract's cost. The population
turns over at rate 1 − β, so its stationary net spending is (1 − β) times the cost of one
worker's contract. `V` and `Λ` contract at rate β, hence the tolerances.
"""
function worker_under(env, p = hopenhayn_nicolini_params; verbosity=0)
    hh = hopenhayn_nicolini_household(p)
    (; V, Λ, moments, policies) = solve_steady_state_given_env!(hh, env;
        vfi_tol=1e-9, vfi_maxiter=60_000, lambda_tol=1e-12, lambda_maxiter=60_000)
    p_find = policies.p_find[:, 1]                     # Search leaf, unemployed slice
    out = (; V, Λ, V_new = V[1, 1], p_find, duration = expected_duration(p_find),
             cost = moments.spending / (1 - p.β), moments.unemployment)
    verbosity > 0 && @printf("  V(week 1) = %.2f, expected spell = %.2f weeks, cost = %.2f, ΣΛ = %.10f\n",
                             out.V_new, out.duration, out.cost, sum(Λ))
    return out
end


# Driver #
#--------#

"""
The benchmark system, then the optimal contract with and without the tax delivering the same
value; each contract is handed to the worker block, whose effort, value and cost are set
against the agency's.
"""
function hopenhayn_nicolini_steady_state(p = hopenhayn_nicolini_params; verbosity=1)
    (; r, V_aut, a_aut) = autarky(p)
    verbosity > 0 && @printf("Autarky: r = %.4e, V_aut = %.2f, effort = %.1f, job-finding = %.3f\n",
                             r, V_aut, a_aut, p.p_aut)

    # The benchmark system and the value it delivers
    verbosity > 0 && @printf("\nBenchmark: %.0f%% of the wage for %d weeks, no tax\n", 100p.replacement, p.weeks)
    bench = worker_under(benchmark_contract(p), p; verbosity)
    weeks = filter(<(p.N_spell), [1, 13, 26, 27, 52, 78])     # the clock's last week closes the contract
    verbosity > 0 && @printf("  job-finding by week %s: %s\n", weeks, join((@sprintf("%.4f", bench.p_find[d]) for d in weeks), " "))

    # The optimal contract at that value, with and without the tax
    results = map((true, false)) do taxes
        agency   = solve_agency(p; taxes)
        contract = optimal_contract(agency, bench.V_new, p)
        worker   = worker_under(contract_env(contract.b, contract.τ), p)
        if verbosity > 0
            @printf("\nOptimal contract, %s:\n", taxes ? "with the tax after reemployment (the paper's)" : "no tax (Shavell–Weiss)")
            @printf("  cost: agency C(V0) = %.2f, worker block %.2f, %.1f%% below the benchmark's %.2f\n",
                    contract.C0, worker.cost, 100(1 - worker.cost / bench.cost), bench.cost)
            println("  week   b/w      τ/w      job-finding")
            for d in weeks
                @printf("  %4d   %.4f  %+.4f   %.4f\n", d, contract.b[d] / p.w, contract.τ[d] / p.w, contract.prob[d])
            end
            @printf("  worker block: V(week 1) = %.2f (agency %.2f)\n", worker.V_new, bench.V_new)
            @printf("  max |p*_block − p_agency| = %.2e, expected spell = %.2f weeks, ΣΛ = %.10f\n",
                    maximum(abs.(worker.p_find .- contract.prob)), worker.duration, sum(worker.Λ))
        end
        (; taxes, contract, worker)
    end
    return (; bench, results, Λ = bench.Λ)
end

if abspath(PROGRAM_FILE) == @__FILE__
    @time hopenhayn_nicolini_steady_state()
end
