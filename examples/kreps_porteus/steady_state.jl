##############################################################################
# Kreps and Porteus (1978) — Figures 1 and 2 solved on the block              #
##############################################################################

# Not a steady state, though the file keeps the examples' name: the paper's problem is one decision
# tree of finite horizon. The driver solves it backward as Theorem 1 does, each stage's `backward!`
# by hand and u0 applied between the periods, and pushes a unit mass through each stage's `forward!`,
# checking that the mass is conserved and that each lottery reached moves it by its own law.

include("model.jl")

using Printf


# Solving one problem #
#---------------------#

"""
Solve `problem` under the time-0 aggregator `u0(z0, y)`: E_{d1}[U] at each node and action, U_{y1} and
U_{y0} at each node, E_{d0}[U_{y0}] at each time-0 action, the action taken and the value.
"""
function solve_problem(hh, problem, u0)
    (; choose_0, draw_0, choose_1, draw_1) = hh
    E1  = copy(backward!(draw_1, terminal_utility(draw_1, problem), NamedTuple()))
    Uy1 = copy(backward!(choose_1, E1, NamedTuple()))
    Uy0 = u0.(history(choose_1, problem), Uy1)                # time 1's scale to time 0's, by hand
    E0  = copy(backward!(draw_0, Uy0, NamedTuple()))
    V   = only(backward!(choose_0, E0, NamedTuple()))
    return (; E1=E1[1, :, :, 1], Uy1=Uy1[1, :, 1, 1], Uy0=Uy0[1, :, 1, 1], E0=vec(E0),
              d0=only(persisted(choose_0).destinations), V)
end

"""
Push a unit mass through the four stages at the policy last solved: the total, and the largest gap of
each lottery reached from its own law, d0's over the nodes and each node's d1 over z1.
"""
function push_mass(hh, problem, d0)
    (; choose_0, draw_0, choose_1, draw_1) = hh
    Λ0 = copy(forward!(choose_0, ones(layout_size(start_layout(choose_0)))))
    Λ1 = copy(forward!(draw_0, Λ0))
    Λ2 = copy(forward!(choose_1, Λ1))
    Λ3 = copy(forward!(draw_1, Λ2))
    zs = payoff_grid(problem)
    node_gap = maximum(abs, Λ1[d0, :, 1, 1] .- problem.d0[d0])
    reached  = filter(n -> Λ1[d0, n, 1, 1] > 0, eachindex(problem.x1))
    d1       = [argmax(Λ2[d0, n, :, 1]) for n in reached]
    z1_gap   = maximum(maximum(abs, Λ3[d0, n, a, :] ./ Λ1[d0, n, 1, 1] .- vec(lottery_law(problem, n, a, zs)))
                       for (n, a) in zip(reached, d1))
    return (; mass=sum(Λ3), node_gap, z1_gap, Λ=Λ3)
end

const AGGREGATORS = (("y²", (z0, y) -> y^2), ("y^½", (z0, y) -> sqrt(y)), ("y", (z0, y) -> y))

"""
Solve `problem` under each aggregator u0 in `AGGREGATORS` and print the time-1 values the figure
annotates under u0 = y², and under each u0 each time-0 action's E_{d0}[U_{y0}], the action taken and
the pushed mass.
"""
function figure_example(name, problem; verbosity::Int=1)
    hh = kreps_porteus_household(problem)
    rows = map(AGGREGATORS) do (label, u0)
        sol = solve_problem(hh, problem, u0)
        (; label, sol..., push_mass(hh, problem, sol.d0)...)
    end
    if verbosity > 0
        println(name, ": U(z0, z1) = (z0 + z1)^½")
        sol = first(rows)
        for n in eachindex(problem.x1)
            @printf("  node %d (z0 = %d): E_d1[U] %s; U_y1 %.3f; u0 = y²: U_y0 %.3f\n", n, problem.z0[n],
                    join((@sprintf("%.3f", sol.E1[n, a]) for a in eachindex(problem.x1[n])), ", "), sol.Uy1[n], sol.Uy0[n])
        end
        println("  u0     E_d0(a)[U_y0]   E_d0(b)[U_y0]   taken   value     mass                node gap   z1 gap")
        for r in rows
            @printf("  %-5s  %13.4f   %13.4f   %-5s   %.4f   %.15f   %.1e    %.1e\n", r.label, r.E0..., "ab"[r.d0], r.V, r.mass, r.node_gap, r.z1_gap)
        end
    end
    return rows
end

"Figure 1's problem: d0(a) against d0(b), each leading to choices at time 1."
figure_1_example(; verbosity::Int=1) = figure_example("Figure 1", figure_1(); verbosity)

"Figure 2's problem: the coin flipped at t = 1 under d0(a), at t = 0 under d0(b)."
figure_2_example(; verbosity::Int=1) = figure_example("Figure 2", figure_2(); verbosity)


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    figure_1_example()
    figure_2_example()
end
