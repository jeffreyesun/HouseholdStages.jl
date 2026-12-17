##############################################################################
# Kőszegi and Rabin (2009) — the decision side, against Propositions 5 and 6 #
##############################################################################

# Not a steady state, though the file keeps the examples' name: the problem has two periods. The
# driver finds personal equilibria by a damped loop from several starting plans, each pass the
# block's `backward!` against the current plan and a move of the plan toward the best response; it
# ranks them by expected utility, the preferred personal equilibrium being the best, and checks it
# against Proposition 5 when W is known and condition (8) when W is uniform. It pushes the
# distribution of W through `forward!` at the preferred plan.

include("model.jl")

using Printf


# Personal equilibrium #
#----------------------#

"""
The period-1 best response to `plan` at each W of `Ws`, read off the block's policy, and the value
V of each W against the plan's expectations.
"""
function best_response(hh, Ws, plan)
    V  = copy(backward!(hh.split, consumption_utility.(hh.c2s), kr_env(plan)))
    c2 = hh.c2s[persisted(hh.split).destinations]
    return (; response = (; c1 = Ws .- c2, c2, plan.f), V)
end

"""
Move `plan` a share `damping` of the way to its best response until the two agree to `tol`: a
personal equilibrium, the plan the consumer follows against the expectations it induces. Its value
E[U_1] is the block's V averaged over W, the plan then being its own best response.
"""
function personal_equilibrium(hh, Ws, plan; damping=0.5, tol=1e-9, maxiter=500)
    for it in 1:maxiter
        (; response, V) = best_response(hh, Ws, plan)
        maximum(abs.(response.c1 .- plan.c1)) < tol && return (; plan = response, value = sum(plan.f .* V))
        c1   = plan.c1 .+ damping .* (response.c1 .- plan.c1)
        plan = (; c1, c2 = Ws .- c1, plan.f)
    end
    @assert false
end

"The personal equilibria reached from each plan in `starts`, with their expected utilities, best first."
function ranked_equilibria(hh, Ws, starts)
    found = map(starts) do (name, start)
        (; name, personal_equilibrium(hh, Ws, start)...)
    end
    return sort(found; by=e -> -e.value)
end

"The plan consuming the share `s` of W in period 1."
share_plan(Ws, f, s) = (; c1 = s .* Ws, c2 = (1 - s) .* Ws, f)

"The plan consuming everything beyond a fixed `c2` in period 1."
bright_line_plan(Ws, f, c2) = (; c1 = Ws .- c2, c2 = fill(c2, length(Ws)), f)


# The paper's conditions #
#------------------------#

"Equation (7)'s c1 when W is known, (1 + η)m′(c1) = (1 + γηλ)m′(W − c1) under m = log."
equation_7(W, p) = W * (1 + p.η) / (2 + p.η + p.γ * p.η * p.λ)

"""
Condition (8)'s relative residual at each W, m′(c1)[1 + Fη + (1 − F)ηλ] / m′(c2)[1 + Fγη + (1 − F)γηλ] − 1,
F the rank of W taken at the middle of its atom.
"""
function condition_8(plan, p)
    F    = cumsum(plan.f) .- plan.f ./ 2
    gain = @. (1 + F * p.η + (1 - F) * p.η * p.λ) / plan.c1
    loss = @. (1 + F * p.γ * p.η + (1 - F) * p.γ * p.η * p.λ) / plan.c2
    return gain ./ loss .- 1
end


# Driver #
#--------#

"Print the personal equilibria in `ranked`, best first, by their c1 range and expected utility."
function print_equilibria(ranked)
    for e in ranked
        @printf("    from %-22s c1 %.4f–%.4f   c1 − c2 %.4f–%.4f   E[U_1] %.6f\n", e.name,
                extrema(e.plan.c1)..., extrema(e.plan.c1 .- e.plan.c2)..., e.value)
    end
end

"""
Section IV's two cases at γ below and above 1/λ: W = 10 known, and W uniform on `N_W` nodes of
[8, 12], each from several starting plans, the preferred personal equilibrium checked against the
paper, and the distribution of W pushed through `forward!` at it.
"""
function koszegi_rabin_example(; γs=(0.2, 0.5), N_W=81, verbosity::Int=1)
    results = map(γs) do γ
        p = KRParams(; γ)

        # Wealth known
        Ws, f = [10.0], [1.0]
        known = ranked_equilibria(kr_household(p; Ws), Ws,
            ["c1 = 0.3·W" => share_plan(Ws, f, 0.3), "the even split" => share_plan(Ws, f, 0.5),
             "c1 = 0.6·W" => share_plan(Ws, f, 0.6), "c1 = 0.8·W" => share_plan(Ws, f, 0.8)])

        # Wealth uniform, learned in period 1
        Ws, f = collect(range(8.0, 12.0; length=N_W)), fill(1 / N_W, N_W)
        hh = kr_household(p; Ws)
        uniform = ranked_equilibria(hh, Ws,
            ["the even split" => share_plan(Ws, f, 0.5), "c1 = 0.7·W" => share_plan(Ws, f, 0.7),
             "c2 = 3 at every W" => bright_line_plan(Ws, f, 3.0)])

        # Mass at the preferred plan
        best = uniform[1].plan
        best_response(hh, Ws, best)
        Λ = copy(forward!(hh.split, copy(f)))
        mass = (; total = sum(Λ), mean_c2 = sum(Λ .* hh.c2s), planned = sum(f .* best.c2))

        (; p, known, uniform, mass)
    end
    if verbosity > 0
        for (; p, known, uniform, mass) in results
            @printf("η = %.1f, λ = %.1f, γ = %.2f (1/λ = %.3f); c2 grid step %.3f\n", p.η, p.λ, p.γ, 1 / p.λ, p.h)
            @printf("  W = 10 known: personal equilibria, best first; Proposition 5's c1 = %.4f\n",
                    p.γ >= 1 / p.λ ? 5.0 : equation_7(10.0, p))
            print_equilibria(known)
            r = condition_8(uniform[1].plan, p)
            @printf("  W uniform on %d nodes of [8, 12]: personal equilibria, best first\n", length(r))
            print_equilibria(uniform)
            @printf("  preferred: c1 increasing in W %s; condition (8)'s relative residual at most %.2e\n",
                    all(diff(uniform[1].plan.c1) .> 0), maximum(abs.(r)))
            @printf("  forward!: mass %.15f, mean c2 %.6f, planned %.6f\n", mass.total, mass.mean_c2, mass.planned)
        end
    end
    return results
end

if abspath(PROGRAM_FILE) == @__FILE__
    koszegi_rabin_example()
end
