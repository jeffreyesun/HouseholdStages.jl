##############################################################################
# Caplin, Dean and Leahy (2019) — Theorem 1, Figure 1 and Examples 2 and 3    #
##############################################################################

# Not a steady state, though the file keeps the examples' name: the paper's problem is one decision.
# The driver finds the optimal unconditional probabilities P(a) by the Blahut–Arimoto step through
# the block, each pass a `backward!` at the current P and a `forward!` of the prior, the new P(a) the
# mass the prior sends to a. The iteration reaches its zeros only in the limit, each P(a) off the
# consideration set shrinking by its Proposition 1 ratio per pass, so once it has converged the
# actions whose ratio is below one are set to exactly zero, as Proposition 1 requires, and the block is
# solved once more there. Proposition 1's conditions are then read off the block's own V.
#
# Consumer Problem 1 is set beside Theorem 1's closed form at Figure 1's four λ; Section 3.1.3's
# consideration set {a₁, a₃}, which meets the necessary conditions only, is shown failing Proposition 1;
# Examples 2 and 3 run on the same block.

include("model.jl")

using Printf

"""
The Blahut–Arimoto iteration of the paper's Section 2.2 through the block `hh`, from the full-support
`P0` until no P(a) moves by more than `tol`: each pass solves the block at the current P and sets
P(a) to the mass the prior sends to a.
"""
function blahut_arimoto(hh, problem, λ, P0; tol=1e-13, max_iter=200_000)
    prior = reshape(problem.μ, :, 1)
    P, gap, iters = P0, Inf, 0
    while gap > tol && iters < max_iter
        backward!(hh, problem.u, (; λ, P))
        P_next = vec(sum(forward!(hh, prior); dims=1))
        gap, P, iters = maximum(abs, P_next .- P), P_next, iters + 1
    end
    gap > tol && @warn "Blahut–Arimoto stopped at gap $gap after $iters passes."
    return (; P, iters)
end

"""
The left side of Proposition 1's condition (3) for each action, from the block's own value
`V(ω) = λ·log Σ_b P(b)·e^{u(b,ω)/λ}`: one on the consideration set, at most one off it.
"""
proposition_1_ratios(problem, V, λ) = vec(sum(problem.μ .* exp.((problem.u .- V) ./ λ); dims=1))

"""
The Shannon optimum of `problem` at cost `λ`: P by Blahut–Arimoto from `P0`, exact zeros where
Proposition 1's ratio is below one, and the block solved there. Returns P, the ratios, the
consideration set, the mass the prior sends to each (state, action) and the passes taken.
"""
function shannon_optimum(problem, λ; P0=fill(1 / size(problem.u, 2), size(problem.u, 2)), rtol=1e-8)
    hh = cdl_household(; problem)
    (; P, iters) = blahut_arimoto(hh, problem, λ, P0)
    V = backward!(hh, problem.u, (; λ, P))
    considered = findall(>(1 - rtol), proposition_1_ratios(problem, V, λ)) ∩ findall(>(0), P)
    P = [a in considered ? P[a] : 0.0 for a in eachindex(P)]
    P ./= sum(P)
    V = copy(backward!(hh, problem.u, (; λ, P)))
    Λ = copy(forward!(hh, reshape(problem.μ, :, 1)))
    return (; P, ratio=proposition_1_ratios(problem, V, λ), considered, V, Λ, iters)
end

"""
Theorem 1's closed form for Consumer Problem 1 with prior `μ` (decreasing) at δ = e^{(u_G−u_B)/λ} − 1:
the size K of the consideration set, P(aᵢ) for each alternative and the posterior that a chosen
alternative is the good one.
"""
function theorem_1(μ, δ)
    M = length(μ)
    S = cumsum(μ)
    K = something(findfirst(k -> k < M && μ[k] > S[k] / (k + δ) >= μ[k+1], 1:M), M)
    P = [i <= K ? (μ[i] * (K + δ) - S[K]) / (δ * S[K]) : 0.0 for i in 1:M]
    return (; K, P, posterior=(1 + δ) * S[K] / (K + δ))
end

"The actions in `set`, by index, as `{a₁, a₃}`."
show_set(set) = "{" * join(("a" * join(Char(0x2080 + d) for d in reverse(digits(i))) for i in set), ", ") * "}"


# Consumer Problem 1 #
#--------------------#

"""
Consumer Problem 1 at each λ of the paper's Figure 1, set beside Theorem 1: the consideration set,
P(a), the posterior that a chosen alternative is good, Proposition 1's ratios, and the mass.
"""
function consumer_problem_1(p=cdl_params; λs=(1.0, 0.5, 0.4, 0.2), verbosity::Int=1)
    rows = map(λs) do λ
        problem = find_the_good(p)
        opt = shannon_optimum(problem, λ)
        thm = theorem_1(problem.μ, exp((p.u_G - p.u_B) / λ) - 1)
        posterior = [opt.Λ[a, a] / sum(opt.Λ[:, a]) for a in opt.considered]
        (; λ, opt..., thm, posterior, mass=sum(opt.Λ), finite=all(isfinite, opt.Λ))
    end
    verbosity > 0 || return rows
    @printf("Consumer Problem 1 (Example 1): %d alternatives, prior ∝ %.1f^(k−1), u_G = %.0f, u_B = %.0f\n",
            p.M, p.β, p.u_G, p.u_B)
    for r in rows
        @printf("  λ = %.1f  (δ = %.4f), %d Blahut–Arimoto passes\n", r.λ, exp((p.u_G - p.u_B) / r.λ) - 1, r.iters)
        @printf("    consideration set %s, Theorem 1 K = %d; largest |ΔP| from Theorem 1 %.1e\n",
                show_set(r.considered), r.thm.K, maximum(abs, r.P .- r.thm.P))
        println("    P(a)              ", join((@sprintf("%.4f", x) for x in r.P), " "))
        println("    Prop. 1 ratios    ", join((@sprintf("%.4f", x) for x in r.ratio), " "))
        @printf("    posterior that a chosen alternative is good: %.6f to %.6f; Theorem 1 %.6f\n",
                extrema(r.posterior)..., r.thm.posterior)
        @printf("    mass %.15f, all finite: %s\n", r.mass, r.finite)
    end
    return rows
end

"""
Section 3.1.3: at λ = 1 the set {a₁, a₃} meets Corollary 1's condition (10), so Blahut–Arimoto
started on it converges to a policy meeting the necessary conditions (3) with equality on a₁ and a₃;
Proposition 1's ratio for a₂ is above one, so the policy is not optimal.
"""
function necessary_not_sufficient(p=cdl_params; verbosity::Int=1)
    problem = find_the_good(p)
    hh = cdl_household(p; problem)
    P0 = [a in (1, 3) ? 0.5 : 0.0 for a in 1:p.M]
    (; P) = blahut_arimoto(hh, problem, p.λ, P0)
    ratio = proposition_1_ratios(problem, backward!(hh, problem.u, (; p.λ, P)), p.λ)
    lhs, rhs = problem.μ[3] / (problem.μ[1] + problem.μ[3]), 1 / (2 + exp((p.u_G - p.u_B) / p.λ) - 1)
    if verbosity > 0
        println("Section 3.1.3: the set {a₁, a₃} at λ = $(p.λ)")
        @printf("  Corollary 1's (10): %.4f > %.4f\n", lhs, rhs)
        @printf("  P(a₁) = %.4f, P(a₃) = %.4f; Prop. 1 ratios a₁ %.6f, a₃ %.6f, a₂ %.6f\n",
                P[1], P[3], ratio[1], ratio[3], ratio[2])
    end
    return (; P, ratio, lhs, rhs)
end


# Consumer Problems 2 and 3 #
#---------------------------#

"""
Example 2 at the four λ its text names: only the safe option at 30, safe and risky at 20, only the
risky options at 2, all at 1.
"""
function example_2(; λs=(30.0, 20.0, 2.0, 1.0), verbosity::Int=1)
    problem = independent_valuations()
    rows = map(λ -> (; λ, shannon_optimum(problem, λ)...), λs)
    if verbosity > 0
        println("Example 2: a₁ pays 5.5 for sure, a₂ … a₆ pay 10 or 0 on independent fair coins")
        for r in rows
            @printf("  λ = %4.0f: consideration set %-24s P(a₁) %.4f, P(each risky) %.4f, ratios %.4f %.4f\n",
                    r.λ, show_set(r.considered), r.P[1], r.P[2], r.ratio[1], r.ratio[2])
        end
    end
    return rows
end

"""
Example 3 at λ = 10: b and c are considered and a is not, though a's expected normalised utility
E z = E e^{u/λ} at the prior exceeds b's.
"""
function example_3(; λ=10.0, verbosity::Int=1)
    problem = correlated_valuations()
    opt = shannon_optimum(problem, λ)
    Ez = vec(sum(problem.μ .* exp.(problem.u ./ λ); dims=1))
    if verbosity > 0
        println("Example 3 (Table 1): a = (5, 5), b = (6, 0), c = (0, 15), two states equally likely, λ = $λ")
        @printf("  E z: a %.2f, b %.2f, c %.2f; consideration set {%s}\n", Ez...,
                join(("abc"[i] for i in opt.considered), ", "))
        @printf("  P %.4f %.4f %.4f; Prop. 1 ratios %.6f %.6f %.6f\n", opt.P..., opt.ratio...)
    end
    return (; opt..., Ez)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    consumer_problem_1()
    necessary_not_sufficient()
    example_2()
    example_3()
end
