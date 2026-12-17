###########################################################################
# Kennan and Walker (2011) — stationary cohorts and their migration       #
###########################################################################

# Mean wages are fixed. One inner solve gives the stationary population of forty cohorts, each
# entering at age 20 in its home state, so the population at age a is a cohort a − 20 years after
# entry, as in the paper's §7 simulations. Migration rates, the kinds of move and out-migration by
# match are read off the moments the location choice carries. A second solve raises one state's
# mean wage by 10% of an average 30-year-old's wage and reads the spatial labour-supply elasticity.

include("model.jl")

using Printf

"Solve the Kennan–Walker block at the mean wages of `env`."
function kennan_walker_steady_state(p = kennan_walker_params, env = kennan_walker_env(p); verbosity::Int = 1)
    hh  = kennan_walker_household(p)
    res = solve_steady_state_given_env!(hh, env)
    verbosity > 0 && @printf("  VFI iters = %d, Λ iters = %d\n", res.history.vfi_iters, res.history.lambda_iters)
    return (; res.V, res.Λ, res.moments, res.history)
end


# Reading the moments #
#---------------------#

"A `[at, locA, locB, age]` population folded to `[state, age]` by the occupied slot."
by_state(M) = dropdims(sum(M[1, :, :, :]; dims=2); dims=2) .+ dropdims(sum(M[2, :, :, :]; dims=1); dims=1)

"An `[at, υA, υB]` moment folded to the match in the occupied slot."
by_match(M) = vec(sum(M[1, :, :]; dims=2)) .+ vec(sum(M[2, :, :]; dims=1))

"The annual migration rate over the ages in `ages`, from by-age movers and population."
rate(moved, alive, ages, p = kennan_walker_params) =
    (i = ages .- p.first_age .+ 1; sum(moved[i]) / sum(alive[i]))

"""
The labour-supply elasticity of state `s` at each age in `ages`: the percent change in its
population against the baseline, per percent change in the wage, `raise` over `wage_30`.
"""
function elasticity(base, raised, s, ages, raise, wage_30, p = kennan_walker_params)
    L, L′ = by_state(base.moments.population), by_state(raised.moments.population)
    i, a = index(s, p), ages .- p.first_age .+ 1
    return (L′[i, a] ./ L[i, a] .- 1) ./ (raise / wage_30)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = kennan_walker_params
    println("Kennan and Walker (2011): migration for expected income, with location matches learned on arrival")
    @time ss = kennan_walker_steady_state(p)
    m = ss.moments
    L = by_state(m.population)

    @printf "  ΣΛ (forty cohorts of 1/40)             : %.12f\n" sum(ss.Λ)
    @assert abs(sum(ss.Λ) - 1) < 1e-10
    @assert sum(m.moved) ≈ sum(m.moves_by_match)          # the stayer type never moves

    println("\n  Annual migration rate (the paper's Table VIII)")
    println("                 all      not at home   at home")
    for (label, ages) in (("20–25", 20:25), ("26–34", 26:34), ("20–34", 20:34), ("35–59", 35:59))
        @printf "    %-8s   %6.2f%%     %6.2f%%     %6.2f%%\n" label 100rate(m.moved, m.alive, ages) 100rate(m.moved .- m.home_moved, m.alive .- m.home_alive, ages) 100rate(m.home_moved, m.home_alive, ages)
    end

    moves = m.to_home + m.to_previous + m.onward
    println("\n  Moves by kind, % of all moves (the paper's Table I, high-school column)")
    @printf "    home %.1f%%   back to the previous location %.1f%%   onward %.1f%%\n" 100m.to_home/moves 100m.to_previous/moves 100m.onward/moves

    out = by_match(m.moves_by_match) ./ by_match(m.mover_by_match)
    println("\n  Out-migration of the mover type by the match where it lives")
    @printf "    υ = −%.3f: %.2f%%   υ = 0: %.2f%%   υ = +%.3f: %.2f%%\n" p.match 100out[1] 100out[2] p.match 100out[3]
    @assert out[1] > out[2] > out[3]

    println("\n  Population by state, % of the age group")
    println("              " * join((@sprintf("%7s", s) for s in p.states)))
    for age in (20, 25, 34, 59)
        shares = L[:, age - p.first_age + 1] ./ sum(L[:, age - p.first_age + 1])
        @printf "    age %2d   %s\n" age join((@sprintf("%6.2f%%", 100x) for x in shares))
    end

    wage_30, raise = 42_850.0, 4_285.0                        # Table III, age 30, median AFQT; 10% of it
    raised = kennan_walker_steady_state(p, kennan_walker_env(p; s=:MO, raise); verbosity=0)
    ε = elasticity(ss, raised, :MO, [25, 30, 35], raise, wage_30, p)
    println("\n  Labour-supply elasticity of MO to a 10% wage rise, after 5 / 10 / 15 years (paper: about 0.5)")
    @printf "    %.3f / %.3f / %.3f\n" ε...
end
