##############################################################################
# Kreps and Porteus (1978), "Temporal Resolution of Uncertainty and Dynamic  #
# Choice Theory" — the dynamic choice problem of Figures 1 and 2             #
##############################################################################

# The individual faces a decision tree with T = 1. At time 0 it chooses an action d0 from a choice
# problem x0; an action is a lottery over pairs (z0, x1), a payoff z0 and the choice problem x1 it
# then faces at time 1. At time 1 it chooses an action d1 from x1, a lottery over the payoff z1. Its
# choices are represented (Theorem 1) by
#
#     U_{y1}(x1) = max_{d1 ∈ x1} E_{d1}[U(z0, z1)],
#     U_{y0}(z0, x1) = u0(z0, U_{y1}(x1)),        U_{y0}(x0) = max_{d0 ∈ x0} E_{d0}[U_{y0}],
#
# the history y1 = (z0). A convex u0 prefers uncertainty resolved early, a concave u0 late; a linear
# u0 is von Neumann–Morgenstern utility on the payoff vector, indifferent to the timing.
#
# The block is four exported stages, in time order:
#
#     Choose₀ ∘ Draw₀ ∘ Choose₁ ∘ Draw₁
#
#   Choose₀ — `ArgmaxStage` on `:d0`, the action taken from x0.
#   Draw₀   — `MarkovStage` on `:node`, the pair (z0, x1) drawn by d0's lottery; a node is a
#             time-1 problem whose lotteries are not yet resolved, and its z0 is the history.
#   Choose₁ — `ArgmaxStage` on `:d1`, an action of the node's x1; −Inf rules out the others.
#   Draw₁   — `MarkovStage` on `:z1`, the payoff drawn by d1's lottery.
#
# u0 is applied by hand between the two periods' `backward!` passes, reading z0 off the node: a stage
# takes expectations of V linearly, and u0 is the nonlinearity between them.

using HouseholdStages


# The paper's problems #
#----------------------#

# A problem lists the time-1 nodes, each with its payoff `z0` and its choice problem `x1`, a list of
# lotteries `z1 => probability`; the time-0 actions `d0`, each a vector of probabilities over the
# nodes; and the terminal utility `U(z0, z1)`.

"""
Figure 1's problem x0: d0(a) gives (3, x1(a)) or (4, x1(b)) with probability ½ each, d0(b) gives
(3, x1(c)) or (3, x1(d)) with probability ¼ each and (4, x1(e)) with probability ½; U = (z0 + z1)^½.
"""
figure_1() = (; z0=[3, 4, 3, 3, 4],
                x1=[[[2 => 0.6, 6 => 0.4], [1 => 0.7, 10 => 0.3]],      # x1(a) = {d1(a), d1(b)}
                    [[1 => 0.4, 5 => 0.6]],                              # x1(b) = {d1(c)}
                    [[2 => 0.8, 6 => 0.2]],                              # x1(c) = {d1(d)}
                    [[2 => 0.4, 6 => 0.6]],                              # x1(d) = {d1(e)}
                    [[1 => 0.4, 5 => 0.6], [0 => 0.5, 7 => 0.5]]],       # x1(e) = {d1(f), d1(g)}
                d0=[[0.5, 0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.25, 0.25, 0.5]],
                U=(z0, z1) -> sqrt(z0 + z1))

"""
Figure 2's problem: z0 = 5 and a fair coin sets z1 to 0 or 10, flipped at t = 1 under d0(a) and at
t = 0 under d0(b); U = (z0 + z1)^½.
"""
figure_2() = (; z0=[5, 5, 5],
                x1=[[[0 => 0.5, 10 => 0.5]], [[0 => 1.0]], [[10 => 1.0]]],
                d0=[[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]],
                U=(z0, z1) -> sqrt(z0 + z1))

"The payoffs z1 any lottery of `problem` can pay, in increasing order."
payoff_grid(problem) = sort(unique(first(o) for x in problem.x1 for d in x for o in d))

"The law of action `d1` of node `node` on the payoffs `zs`; zero where x1 has no such action."
function lottery_law(problem, node, d1, zs)
    x = problem.x1[node]
    d1 > length(x) && return zeros(length(zs), 1)
    return reshape([sum((p for (z, p) in x[d1] if z == zᵢ); init=0.0) for zᵢ in zs], :, 1)
end


# Decision block assembly #
#-------------------------#

"""
The layout with the given values on each axis. The axes the pass has yet to reach hold one
placeholder value.
"""
kp_layout(; d0=[0], node=[0], d1=[0], z1=[0]) =
    GriddedLayout(:d0 => Discrete(d0), :node => Discrete(node), :d1 => Discrete(d1), :z1 => Discrete(z1))

"""
The four stages of `problem`, in time order: `choose_0` and `draw_0` are period 0, `choose_1` and
`draw_1` period 1. They are returned apart because u0 is applied between the periods by hand.
"""
function kreps_porteus_household(problem=figure_1())
    D0, N, D1 = eachindex(problem.d0), eachindex(problem.x1), 1:maximum(length, problem.x1)
    zs = payoff_grid(problem)

    chosen_0 = kp_layout(; d0=D0)
    drawn_0  = kp_layout(; d0=D0, node=N)
    chosen_1 = kp_layout(; d0=D0, node=N, d1=D1)
    drawn_1  = kp_layout(; d0=D0, node=N, d1=D1, z1=zs)

    feasible = (; node) -> reshape([d1 <= length(problem.x1[node]) ? 0.0 : -Inf for d1 in D1], :, 1)
    choose_0 = ArgmaxStage(kp_layout(), chosen_0; axis=:d0, reward=zeros(length(D0), 1))
    draw_0   = MarkovStage(chosen_0, drawn_0; axis=:node, transition_matrix=(; d0) -> reshape(problem.d0[d0], :, 1))
    choose_1 = ArgmaxStage(drawn_0, chosen_1; axis=:d1, reward=feasible)
    draw_1   = MarkovStage(chosen_1, drawn_1; axis=:z1, transition_matrix=(; node, d1) -> lottery_law(problem, node, d1, zs))
    return (; choose_0, draw_0, choose_1, draw_1)
end

"The terminal utility U(z0, z1) on each end cell of `draw_1`, the value `backward!` starts from."
terminal_utility(draw_1, problem) = [problem.U(problem.z0[c.node], c.z1) for c in cell_array(end_layout(draw_1))]

"The history z0 of each start cell of period 1, which u0 reads."
history(choose_1, problem) = [problem.z0[c.node] for c in cell_array(start_layout(choose_1))]
