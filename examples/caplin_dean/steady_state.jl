##############################################################################
# Caplin and Dean (2015) — Appendix 2's example and Theorem 1's construction  #
##############################################################################

# Not a steady state, though the file keeps the examples' name: the paper's problem is one decision.
# The driver solves the block by one `backward!` from u(a, ω) at the caller's attention costs K and
# pushes a unit mass through `forward!`, reading off the strategy taken and the state-dependent
# choice P(a | ω) the paper's data record. G(A, π) is the block's value when π is the only strategy
# it may take.
#
# Appendix 2 is the paper's example of why no strictly monotone K need exist. Theorem 1 is run on a
# data set stated here over four of the draft's Experiment 3 problems: the revealed strategies are
# read off the data, K is built from them as the theorem's proof builds it, and the block, given that
# K, reproduces the data.

include("model.jl")

using Printf


# Solving one problem #
#---------------------#

"""
Solve `hh` for `problem` at attention costs `K` by one `backward!` from u(a, ω), and push a unit mass
through `forward!`: the value, the strategy taken, the state-dependent choice q[ω, a] = P(a | ω), the
pushed mass and its total.
"""
function solve_block(hh, problem, K)
    V = only(backward!(hh, outcome_utility(hh, problem), (; K)))
    Λ = copy(forward!(hh, ones(layout_size(start_layout(hh)))))
    joint = dropdims(sum(Λ; dims=(1, 2)); dims=(1, 2))                     # mass on [action, state]
    return (; V, chosen=argmax(vec(sum(Λ; dims=2:4))), q=permutedims(joint ./ sum(joint; dims=1)), Λ, mass=sum(Λ))
end

"""
G(A, π) for each of the `n` strategies of `hh`: the block's value when π is the only strategy it may
take, at no cost.
"""
gross_values(hh, problem, n) = [solve_block(hh, problem, [i == l ? 0.0 : Inf for i in 1:n]).V for l in 1:n]

"The action taken at each signal of the strategy the block took, from the mass it pushed."
actions_taken(Λ, chosen) = [argmax(vec(sum(Λ[chosen, γ, :, :]; dims=2))) for γ in axes(Λ, 2) if sum(Λ[chosen, γ, :, :]) > 0]


# Appendix 2: no strong Blackwell #
#---------------------------------#

"""
The paper's online Appendix 2: π*, right with probability ¾, and the inattentive I have the same gross
value, so the data's π* is chosen only if it costs no more than I. At each cost of π* in `K_star`,
I's being zero, the strategy taken, the value and the data's choice probabilities.
"""
function no_strong_blackwell_example(; K_star=(0.0, 0.01, 1.0), verbosity::Int=1)
    problem    = no_strong_blackwell()
    strategies = [accurate_signal(0.75), inattentive()]
    hh = caplin_dean_household(problem, strategies)
    G = gross_values(hh, problem, 2)
    utilities = [problem.u' * posterior(strategies[1], problem.μ, γ) for γ in 1:2]
    rows = map(k -> (; K_star=k, solve_block(hh, problem, [k, 0.0])...), K_star)
    if verbosity > 0
        println("Appendix 2 (No Strong Blackwell): a = (10, 0), b = (0, 10), c = (7.5, 7.5), two states equally likely")
        @printf("  G(A, π*) = %.4f, G(A, I) = %.4f\n", G...)
        for (γ, Eu) in enumerate(utilities)
            @printf("  π*'s signal %d, posterior (%.2f, %.2f): expected utility of a, b, c %.2f %.2f %.2f\n",
                    γ, posterior(strategies[1], problem.μ, γ)..., Eu...)
        end
        println("  K(π*)   taken   actions   value    q(a|ω₁)  q(b|ω₂)  q(c|ω₁)  mass")
        for r in rows
            @printf("  %5.2f   %-5s   %-7s   %.4f   %.4f   %.4f   %.4f   %.15f\n", r.K_star, ("π*", "I")[r.chosen],
                    join(("abc"[a] for a in actions_taken(r.Λ, r.chosen)), ", "), r.V, r.q[1, 1], r.q[2, 2], r.q[1, 3], r.mass)
        end
    end
    return (; G, utilities, rows)
end


# Theorem 1: the cost function built from data #
#----------------------------------------------#

"""
The revealed attention strategy of state-dependent choice data `q[ω, a]` under prior `μ` (the draft's
Definitions 6 and 7): one signal per distinct revealed posterior of the chosen actions, its
probability in state ω the data's probability of choosing those actions there.
"""
function revealed_strategy(q, μ)
    chosen   = filter(a -> any(>(0), q[:, a]), axes(q, 2))
    revealed = [(μ .* q[:, a]) ./ sum(μ .* q[:, a]) for a in chosen]
    return [sum(q[ω, a] for (a, r) in zip(chosen, revealed) if r == γ) for γ in unique(revealed), ω in axes(q, 1)]
end

"""
The attention costs of Theorem 1's proof from `B[j, l]` = G(A_j, π_l), each problem's gross value
under each revealed strategy: prices with G(A_j, π_j) − K_j ≥ G(A_j, π_l) − K_l for every j and l,
which exist if and only if no cycle of reassignments raises gross value (NIAC). K_l is the longest
path to l from `root` in steps G(A_j, π_l) − G(A_j, π_j), so K(π_root) = 0.
"""
function revealed_costs(B; root=1)
    W = B .- [B[j, j] for j in axes(B, 1)]
    K = [l == root ? 0.0 : -Inf for l in axes(B, 2)]
    for _ in axes(B, 1)
        K = max.(K, vec(maximum(K .+ W; dims=1)))
    end
    @assert all(K .>= vec(maximum(K .+ W; dims=1)) .- 1e-12)          # NIAC: no improving cycle
    return K
end

"Data choosing c on the signal for ω₁ and b on the one for ω₂, each right with probability `p`."
attentive_data(p) = [0.0 1-p p; 0.0 p 1-p]

"""
Theorem 1's construction on stated data over Experiment 3's problems 9 to 12: problem 9 inattentive,
choosing a; problems 10 to 12 attentive, right with probability `accuracy`. K is built on the revealed
strategies, +Inf on the `extra` strategies, and each problem's block, the data's strategy listed
first so that ties fall to it, is solved at that K: the optimal set, the strategy taken and the
largest gap between the block's P(a | ω) and the data's.
"""
function theorem_1_example(; accuracy=(0.7, 0.8, 0.9), extra=[accurate_signal(1.0), accurate_signal(0.6)], verbosity::Int=1)
    problems = experiment_3()
    data = [[1.0 0.0; 1.0 0.0], attentive_data.(accuracy)...]
    revealed = [revealed_strategy(q, A.μ) for (q, A) in zip(data, problems)]
    strategies, J = [revealed; extra], length(revealed)
    blocks = map(eachindex(problems)) do j
        order = [j; setdiff(eachindex(strategies), j)]
        (; order, hh=caplin_dean_household(problems[j], strategies[order]))
    end
    G = [gross_values(b.hh, A, length(strategies))[invperm(b.order)] for (b, A) in zip(blocks, problems)]
    K = [revealed_costs([G[j][l] for j in 1:J, l in 1:J]); fill(Inf, length(extra))]
    rows = map(eachindex(problems)) do j
        sol = solve_block(blocks[j].hh, problems[j], K[blocks[j].order])
        net = G[j] .- K
        (; net, optimal=findall(>=(maximum(net) - 1e-12), net), taken=blocks[j].order[sol.chosen],
           V=sol.V, gap=maximum(abs, sol.q .- data[j]), sol.mass)
    end
    if verbosity > 0
        names = ["I", (@sprintf("π%.1f", p) for p in accuracy)..., "full", "π0.6"]
        println("Theorem 1 on Experiment 3's problems 9 to 12: a = (23, 23), b = (20, 25), c = (30, 10), (35, 5), (40, 0)")
        println("  data: problem 9 chooses a; problems 10 to 12 choose c on ω₁'s signal and b on ω₂'s, right with probability ",
                join(accuracy, ", "))
        println("  G(A_j, π) for the strategies ", join(names, ", "))
        for (j, g) in enumerate(G)
            @printf("    problem %2d: %s\n", 8 + j, join((@sprintf("%.4f", x) for x in g), " "))
        end
        println("  K: ", join((@sprintf("%.4f", k) for k in K), " "))
        println("  problem   G − K                                              optimal set   taken   value    max|Δq|   mass")
        for (j, r) in enumerate(rows)
            @printf("  %2d        %-50s %-13s %-7s %.4f   %.1e   %.15f\n", 8 + j, join((@sprintf("%.4f", x) for x in r.net), " "),
                    join(names[r.optimal], ", "), names[r.taken], r.V, r.gap, r.mass)
        end
    end
    return (; revealed, G, K, rows)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    no_strong_blackwell_example()
    theorem_1_example()
end
