##########################################################################
# Mazzocco (2007) — the limited-commitment household, solved back and run #
##########################################################################

# Not a steady state, though the file keeps the examples' name: married life lasts T periods. The
# driver solves the periods back by hand. Each period the planner's block chooses saving at every
# weight; each member's value follows that policy; and, from the second period on, the weight is moved
# along its axis to the nearest one at which both members' values reach their reservation utilities,
# interpolating between nodes. A member's reservation utility is its value of living alone with the
# share κ of the household's wealth. A cohort starting at zero wealth and weight M0 is then pushed
# forward through the periods' seated stages.

include("model.jl")

using Printf


# Reservation utilities #
#-----------------------#

"""
Each member's reservation utility at the start of every period, on the household layout: its value
alone, solved back from T, read at the share κ of the household's wealth and copied across M.
"""
function reservation_utilities(p)
    leave = leaving(p)
    map(1:2) do i
        alone, last = single_block(i, p), single_block(i, p; last = true)
        S = copy(backward!(last, zeros(layout_size(end_layout(last))), NamedTuple()))
        ū = Vector{Array{Float64, 3}}(undef, p.T)
        for t in p.T:-1:1
            t < p.T && (S = copy(backward!(alone, S, NamedTuple())))
            ū[t] = repeat(copy(backward!(leave, S, NamedTuple())), 1, 1, 2p.N_M + 1)
        end
        ū
    end
end


# Moving the weight #
#-------------------#

"The tolerance within which a moved weight's member value must equal its reservation utility."
const MEET_TOL = 1e-10

"""
The weight at which the piecewise-linear interpolant of `v` on `Ms` first reaches `ū`, `v` increasing
along `Ms`: the first node where `v` reaches it there already, `nothing` where it never does.
"""
function lowest_weight(v, ū, Ms)
    v[1] >= ū && return Ms[1]
    k = findfirst(>=(ū), v)
    k === nothing && return nothing
    return Ms[k-1] + (ū - v[k-1]) / (v[k] - v[k-1]) * (Ms[k] - Ms[k-1])
end

"The weight at which `v`, decreasing along `Ms`, last reaches `ū`; the mirror of `lowest_weight`."
highest_weight(v, ū, Ms) = lowest_weight(reverse(v), ū, reverse(Ms))

"""
The moved weight at every cell, M clamped to [M_lo, M_hi], M_lo where member 1's value reaches ū1
and M_hi where member 2's does, and the (a, ω) at which no weight on the grid serves both.
"""
function moved_weights(V1, V2, ū1, ū2, Ms)
    moved    = similar(V1)
    unserved = falses(size(V1)[1:2])
    for I in CartesianIndices(unserved)
        lo = lowest_weight(V1[I, :], ū1[I, 1], Ms)
        hi = highest_weight(V2[I, :], ū2[I, 1], Ms)
        if lo === nothing || hi === nothing || lo > hi
            unserved[I] = true
            lo, hi = something(lo, Ms[end]), something(hi, Ms[1])
            lo > hi && (lo = hi = (lo + hi) / 2)
        end
        moved[I, :] .= clamp.(Ms, lo, hi)
    end
    return (; moved, unserved)
end


# Solving the periods back #
#--------------------------#

"The planner's saving leaf, whose persisted destinations are its policy on the cash grid."
saving_leaf(plan) = components(plan)[findfirst(c -> c isa ContinuousArgmaxStage, components(plan))]

"""
The periods solved back from T. Per period: the planner's `backward!` from M·V1′ + V2′; each member's
value along its policy; from the second period on, the weight move seated and both values read at
the moved weight. With `bind = false` no reservation utility binds and the weight never moves.
"""
function solve_periods(p; bind = true)
    layout = household_layout(p)
    Ms     = reshape(axisvalues(weight_axis(p)), 1, 1, :)
    cash   = axisvalues(wealth_axis(p))
    ū      = bind ? reservation_utilities(p) : [fill(fill(-Inf, layout_size(layout)), p.T) for _ in 1:2]
    plans  = [mazzocco_household(p; last = t == p.T) for t in 1:p.T]
    moves, member = [weight_move(p) for _ in 1:p.T], member_block(p)
    V1 = V2 = zeros(layout_size(layout))
    unserved = [falses(layout_size(layout)[1:2]) for _ in 1:p.T]
    checks   = (; moved = 0, slack = Inf, meet_gap = 0.0)
    for t in p.T:-1:1
        continuation = t == p.T ? zeros(layout_size(end_layout(plans[t]))) : Ms .* V1 .+ V2
        backward!(plans[t], continuation, NamedTuple())
        saving = copy(persisted(saving_leaf(plans[t])).destinations)
        flows  = [member_utility.(cash .- saving, Ms, i, p) for i in 1:2]
        V1, V2 = (copy(backward!(member, V, (; flow, saving))) for (V, flow) in zip((V1, V2), flows))
        t == 1 && continue
        weights = moved_weights(V1, V2, ū[1][t], ū[2][t], vec(Ms))
        unserved[t] = weights.unserved
        V1, V2 = (copy(backward!(moves[t], V, (; weights.moved))) for V in (V1, V2))
        checks = participation_checks(checks, V1, V2, ū[1][t], ū[2][t], weights.moved, Ms, unserved[t])
    end
    return (; plans, moves, ū, checks, unserved)
end

"""
The running checks of the participation constraints, at the (a, ω) where a weight serves both
members: the cells whose weight moved, the smallest V − ū over both members, and the largest
|V − ū| of the member whose constraint moved the weight, member 1 where it rose and member 2 where it fell.
"""
function participation_checks(checks, V1, V2, ū1, ū2, moved, Ms, unserved)
    served = repeat(.!unserved, 1, 1, size(V1, 3))
    up, down = served .& (moved .> Ms), served .& (moved .< Ms)
    gaps = vcat(abs.(V1 .- ū1)[up], abs.(V2 .- ū2)[down], 0.0)
    return (; moved = checks.moved + count(up) + count(down),
              slack = min(checks.slack, minimum((V1 .- ū1)[served]), minimum((V2 .- ū2)[served])),
              meet_gap = max(checks.meet_gap, maximum(gaps)))
end

"The smallest increase of a reservation utility from one wealth node to the next, over members, periods and incomes: Assumption 4 asks it to be nonnegative."
smallest_rise(ū) = minimum(minimum(diff(u[:, :, 1]; dims = 1)) for us in ū for u in us)


# The cohort #
#------------#

"""
A cohort at zero wealth and weight M0, incomes at their stationary shares, pushed through the periods'
seated stages: the weight move from the second period on, then the planner's period. Records at
each period's start the mass, the mass on (a, ω) no weight serves, the share at the debt limit, and
after the move the mean wealth and the share whose weight has left M0.
"""
function run_cohort(sol, p)
    as = axisvalues(wealth_axis(p))
    Λ  = zeros(layout_size(household_layout(p)))
    Λ[findfirst(==(0.0), as), :, p.N_M + 1] .= 0.25
    path = (; mass = Float64[], unserved = Float64[], at_limit = Float64[], wealth = Float64[], moved = Float64[])
    local last_start
    for t in 1:p.T
        push!(path.mass, sum(Λ))
        push!(path.unserved, sum(dropdims(sum(Λ; dims = 3); dims = 3)[sol.unserved[t]]))
        push!(path.at_limit, sum(Λ[1, :, :]))
        t > 1 && (Λ = copy(forward!(sol.moves[t], Λ)))
        push!(path.wealth, sum(Λ .* as))
        push!(path.moved, max(0.0, 1 - sum(Λ[:, :, p.N_M + 1])))
        last_start = Λ
        Λ = copy(forward!(sol.plans[t], Λ))
    end
    return (; path, Λ, by_income = weight_by_income(last_start, p))
end

"The mean log weight by joint income state in the distribution `Λ`."
function weight_by_income(Λ, p)
    logM = reshape(log.(axisvalues(weight_axis(p))), 1, 1, :)
    return vec(sum(Λ .* logM; dims = (1, 3)) ./ sum(Λ; dims = (1, 3)))
end


# Driver #
#--------#

"""
Solve the household with and without binding reservation utilities, check that each weight moved
meets its member's reservation utility, and push a cohort through both.
"""
function mazzocco_example(p = mazzocco_params; verbosity::Int = 1)
    rows = map((false, true)) do bind
        sol = solve_periods(p; bind)
        (; bind, sol.checks, unserved_cells = sol.unserved, rise = bind ? smallest_rise(sol.ū) : NaN, run_cohort(sol, p)...)
    end
    if verbosity > 0
        @printf("Mazzocco limited commitment: T = %d, β = %.2f, R = %.2f, γ = %.1f, ψ = %.2f, P = %.1f, incomes %.1f/%.1f, ρ = %.2f, κ = %.2f, b = %.1f\n",
                p.T, p.β, p.R, p.γ, p.ψ, p.P, p.y_lo, p.y_hi, p.ρ, p.κ, p.b)
        @printf("%d wealth × 4 income × %d weight nodes, M on [%.2f, %.2f]\n",
                length(axisvalues(wealth_axis(p))), 2p.N_M + 1, extrema(axisvalues(weight_axis(p)))...)
        for r in rows
            println(r.bind ? "reservation utilities: alone with κ of the wealth (smallest rise in wealth $(@sprintf("%.3e", r.rise)))" :
                             "reservation utilities: never binding")
            @printf("  cells whose weight moved %d; (a, ω) no weight serves %d, the cohort's mass there at most %.2e\n",
                    r.checks.moved, sum(count, r.unserved_cells), maximum(r.path.unserved))
            @printf("  where served: smallest V − ū %.3e; largest |V − ū| of the member who moved the weight %.2e, within %.0e: %s\n",
                    r.checks.slack, r.checks.meet_gap, MEET_TOL, r.checks.meet_gap <= MEET_TOL)
            @printf("  mean log M in period T by income (y1, y2) lo/lo, lo/hi, hi/lo, hi/hi: %s\n",
                    join((@sprintf("%+.4f", x) for x in r.by_income), ", "))
            println("  t   mass                mean wealth   share off M0   at −b")
            for t in 1:p.T
                @printf("  %-3d %.15f   %8.4f      %8.4f       %.4f\n", t, r.path.mass[t], r.path.wealth[t], r.path.moved[t], r.path.at_limit[t])
            end
            @printf("  end %.15f\n", sum(r.Λ))
        end
    end
    return (; rows, Λ = rows[end].Λ)
end

if abspath(PROGRAM_FILE) == @__FILE__
    @time mazzocco_example()
end
