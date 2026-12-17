##############################################################
# Cooley–Quadrini (2001) — stationary size–age distribution   #
##############################################################

# Partial equilibrium: one stationary V/Λ solve over `(e, z)` with entry and exit. Mass is not
# conserved; the stationary firm mass settles at entrant inflow over the exit rate, and every
# reported average divides by it.
#
# Growth and exit by size and by age are read by pushing small populations through the solved
# block with its own `forward!`, pairing the moments on each sweep with `compute_moments!`. The
# block is linear in the mass it is given apart from the entrants it adds; subtracting the sweep
# of an empty population removes them, leaving what happens to the population pushed in.

include("model.jl")

using Printf


# Pushing populations through the solved block #
#----------------------------------------------#

"One forward sweep of `Λ` through the solved block, its moments paired on that sweep; returns the next population."
function sweep!(firm, Λ, env)
    Λ_next = copy(forward!(firm, Λ))
    compute_moments!(firm, Λ, env)
    return Λ_next
end

"The sweep of an empty population: the entrants alone, the cohort of age 0."
function empty_sweep(firm, env, dims)
    Λ_next = sweep!(firm, zeros(dims), env)
    m      = moments(firm)
    return (; Λ_next, continuing = m.continuing, k = m.mean_k, b = m.mean_b)
end

"""
One period of the solved block applied to `Λ`, entrants removed: the population at the next
period boundary, the mass entering the block, and the choice moments (continuing mass, capital,
debt) of `Λ` alone.
"""
function push_through(firm, Λ, env, empty)
    Λ_next = sweep!(firm, Λ, env) .- empty.Λ_next
    m      = moments(firm)
    return (; Λ_next, mass_in = m.mass_in, continuing = m.continuing - empty.continuing,
              k = m.mean_k - empty.k, b = m.mean_b - empty.b)
end

"""
A firm entering the period at net-worth node `i` and productivity node `j`: its exit
probability this period, the capital it picks if it continues, and the log growth of its
expected capital from this period's pick to next period's.
"""
function growth_and_exit(firm, env, empty, dims, i, j)
    Λ = zeros(dims); Λ[i, j, 1, 1] = 1.0
    now = push_through(firm, Λ, env, empty)
    exit = 1 - now.continuing
    now.continuing > 1e-9 || return (; exit, k = NaN, growth = NaN)
    nxt = push_through(firm, now.Λ_next, env, empty)
    k_now = now.k / now.continuing
    return (; exit, k = k_now, growth = log(nxt.k / nxt.continuing / k_now))
end

"The entrant cohort of mass `M` followed for `A` periods: survivors' mass, exit rate, mean capital and leverage by age."
function cohort_profile(firm, env, empty, M, A)
    rows = [(; age = 0, mass = empty.continuing, exit = 1 - empty.continuing / M,
               k = empty.k / empty.continuing, lev = empty.b / empty.k)]
    Λ = empty.Λ_next
    for a in 1:A
        s = push_through(firm, Λ, env, empty)
        push!(rows, (; age = a, mass = s.continuing, exit = 1 - s.continuing / s.mass_in,
                       k = s.k / s.continuing, lev = s.b / s.k))
        Λ = s.Λ_next
    end
    return rows
end


# Small against large firms, conditional on productivity #
#--------------------------------------------------------#

"""
The exit rate this period of the population entering the period at net-worth and productivity
nodes `cells` with masses `w`: one sweep of it, continuing mass over the mass pushed in.
"""
function exit_rate(firm, env, empty, dims, cells, w)
    Λ = zeros(dims)
    for (c, m) in zip(cells, w)
        Λ[c, 1, 1] = m
    end
    s = push_through(firm, Λ, env, empty)
    return 1 - s.continuing / s.mass_in
end

"""
Split firms entering the period (nodes `cells` with weights `w`, net worth `e` and
per-firm results `profile`) at the weighted median of net worth; return each half's exit
rate and its continuers' weighted capital growth.
"""
function small_vs_large(firm, env, empty, dims, cells, profile, w, e)
    order  = sortperm(e)
    cells, profile, w = cells[order], profile[order], w[order]
    cut    = findfirst(>=(0.5), cumsum(w) ./ sum(w))
    halves = (1:cut, cut+1:length(w))
    exit   = map(h -> exit_rate(firm, env, empty, dims, cells[h], w[h]), halves)
    growth = map(halves) do h
        stay = w[h] .* (1 .- getfield.(profile[h], :exit))
        keep = stay .> 0
        sum(stay[keep] .* getfield.(profile[h], :growth)[keep]) / sum(stay[keep])
    end
    return (; exit, growth)
end


# Steady state #
#--------------#

"""
Solve the stationary distribution and read off the size profile of growth and exit by
productivity and the age profile of an entrant cohort.
"""
function cooley_quadrini_steady_state(p = cooley_quadrini_params)
    firm = cooley_quadrini_firm(p)
    env  = cooley_quadrini_env(p)
    (; V, Λ, moments, history) = solve_steady_state_given_env!(firm, env)

    dims        = size(Λ)
    e_grid      = net_worth_grid(p)
    z_grid, P_z = productivity(p)
    empty       = empty_sweep(firm, env, dims)

    profile  = [growth_and_exit(firm, env, empty, dims, i, j) for i in 1:p.N_e, j in 1:p.N_z]
    entering = moments.entering_mass
    cells    = CartesianIndices((p.N_e, p.N_z))
    halve(h...) = small_vs_large(firm, env, empty, dims, h...)
    halves   = [halve(cells[:, j], profile[:, j], entering[:, j], e_grid) for j in 1:p.N_z]
    pooled   = halve(vec(cells), vec(profile), vec(entering), vec(repeat(e_grid, 1, p.N_z)))
    cohort   = cohort_profile(firm, env, empty, p.M, 20)
    return (; V, Λ, mass = moments.mass, moments, history, e_grid, z_grid, profile, entering, halves, pooled, cohort)
end


# Reporting #
#-----------#

function report(out, p)
    (; V, Λ, mass, moments, history, e_grid, z_grid, profile, entering, halves, pooled, cohort) = out
    @printf "Cooley–Quadrini (2001): α = %.2f, δ = %.2f, r = %.3f, β = %.3f, θ = %.2f, φ = %.2f, c_f = %.2f, ξ = %.3f\n" p.α p.δ p.r p.β p.θ p.φ p.c_f p.ξ
    @printf "  VFI iters / Λ iters        : %d / %d\n" history.vfi_iters history.lambda_iters
    @printf "  V finite                   : %s\n" all(isfinite, V)
    @printf "  stationary firm mass ΣΛ    : %.4f  (entrants M = %.2f per period)\n" mass p.M
    @printf "  normalised ΣΛ / mass       : %.8f\n" sum(Λ ./ mass)
    @printf "  exit rate (M / mass)       : %.4f  (exogenous part ξ = %.3f)\n" p.M / mass p.ξ
    @printf "  mean net worth E[e]        : %.3f\n" moments.mean_e / mass
    @printf "  mean capital E[k']         : %.3f\n" moments.mean_k / moments.continuing
    @printf "  aggregate leverage b'/k'   : %.3f\n" moments.mean_b / moments.mean_k
    @printf "  share issuing equity       : %.4f\n" moments.issuing / moments.continuing
    @printf "  collateral cap on b'/k'    : %.3f\n" p.θ * (1 - p.δ) / (1 + p.r)
    @printf "  share borrowing at the cap : %.4f\n" moments.at_cap / moments.continuing

    println("\n--- Exit, capital and growth by net worth, conditional on productivity ---")
    for j in (2, (p.N_z + 1) ÷ 2, p.N_z - 1)
        @printf "  z = %.3f\n    %10s %10s %10s %12s\n" z_grid[j] "e" "exit" "k'" "growth k'"
        for i in 1:8:p.N_e
            s = profile[i, j]
            @printf "    %10.3f %10.4f %10.3f %12.4f\n" e_grid[i] s.exit s.k s.growth
        end
    end

    println("\n--- Small (below median net worth) against large firms, by productivity ---")
    @printf "  %8s %8s %12s %12s %12s %12s\n" "z" "share" "exit small" "exit large" "grow small" "grow large"
    share = vec(sum(entering; dims = 1)) ./ sum(entering)
    for j in 1:p.N_z
        h = halves[j]
        @printf "  %8.3f %8.3f %12.4f %12.4f %12.4f %12.4f\n" z_grid[j] share[j] h.exit... h.growth...
    end
    @printf "  %8s %8.3f %12.4f %12.4f %12.4f %12.4f\n" "all" 1.0 pooled.exit... pooled.growth...
    faster    = [h.growth[1] > h.growth[2] for h in halves]
    surviving = [all(isfinite, h.growth) for h in halves]
    @printf "  small firms grow faster, all firms pooled : %s\n" pooled.growth[1] > pooled.growth[2]
    @printf "  small firms grow faster, by z             : %d of %d productivity levels with survivors, %.3f of firms\n" count(faster) count(surviving) sum(share[faster])
    @printf "  small firms exit at least as often, every z : %s\n" all(h -> h.exit[1] >= h.exit[2] - 1e-9, halves)

    println("\n--- Entrant cohort by age ---")
    @printf "  %4s %10s %10s %10s %10s\n" "age" "survivors" "exit" "mean k'" "b'/k'"
    for r in cohort
        r.age in (0, 1, 2, 3, 4, 5, 7, 10, 15, 20) || continue
        @printf "  %4d %10.4f %10.4f %10.3f %10.3f\n" r.age r.mass r.exit r.k r.lev
    end
    g_age = diff(log.([r.k for r in cohort]))
    @printf "  capital growth age 0→1 / 2→3 / 5→6 / 15→16 : %.4f / %.4f / %.4f / %.4f\n" g_age[1] g_age[3] g_age[6] g_age[16]
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = cooley_quadrini_params
    println("Solving the Cooley–Quadrini stationary firm distribution…")
    @time out = cooley_quadrini_steady_state(p)
    report(out, p)
end
