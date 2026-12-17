###########################################################################
# Greenwood, Seshadri and Vandenbroucke — 1900 steady state and the century #
###########################################################################

# The initial steady state is the balanced-growth path at 1900's wage and time cost: the caller
# iterates generations with `forward!` to find the population growth rate `n̄` and the stationary
# distribution of productivity, then solves the block at that `n̄`. The caller's path then carries
# the population through 20-year generations to 2020: wages grow 35% a generation, and household
# technology cuts the time cost of a child from 0.25 to 0.15 between the 1940 and 1960 generations.

include("model.jl")

using Printf


"Iterate generations at the seated policy, returning the stationary distribution and its growth rate `n̄`."
function balanced_growth(hh, nbar0; env = gsv_env(1.0, 1.0), tol = 1e-12, max_gen = 5_000)
    Λ    = fill(1.0 / prod(layout_size(start_layout(hh))), layout_size(start_layout(hh)))
    nbar = nbar0
    for _ in 1:max_gen
        Λ_next = copy(forward!(hh, Λ))
        compute_moments!(hh, Λ, env)
        mass   = moments(hh).mass_out
        nbar   = nbar0 * mass
        Λ_next ./= mass
        done   = maximum(abs.(Λ_next .- Λ)) < tol
        Λ      = Λ_next
        done && break
    end
    return Λ, nbar
end

"The caller's path: generation years, wages and the time cost of a child."
function century_path()
    years = 1900:20:2020
    w     = [1.35^(t - 1) for t in eachindex(years)]
    τ     = [y < 1960 ? 0.25 : 0.15 for y in years]
    return years, w, τ
end

"Solve the 1900 steady state and carry the population along the century's path."
function gsv_century(p = gsv_params)
    hh = gsv_household(p)
    years, w, τ = century_path()

    vfi = solve_vfi_steady_state_given_env!(hh, gsv_env(w[1], τ[1]))
    Λ0, nbar = balanced_growth(hh, 1.0; env = gsv_env(w[1], τ[1]))
    ss  = solve_steady_state_given_env!(hh, gsv_env(w[1], τ[1], nbar); V_init = vfi.V, Λ_init = Λ0)
    n_z = ss.moments.n_by_z ./ ss.moments.mass_by_z

    env_path = [gsv_env(w[t], τ[t]) for t in eachindex(years)]
    tr = solve_transition_given_env_path!(hh, env_path; Λ_0 = Λ0, V_T = zero(ss.V))
    fertility  = [m.births / m.adults for m in tr.moments_path]
    population = [m.mass_in for m in tr.moments_path]
    return (; ss, nbar, n_z, years, w, τ, fertility, population, p)
end


if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the GSV 1900 steady state and the century's path…")
    @time sol = gsv_century()
    (; ss, nbar, n_z, years, w, τ, fertility, population, p) = sol
    @printf "1900 steady state:\n"
    @printf "  ΣΛ                      = %.6f\n" sum(ss.Λ)
    @printf "  growth factor n̄         = %.4f children per adult per generation (%.3f per couple)\n" nbar 2nbar
    println("  fertility by productivity (grid | closed form):")
    for (i, z) in enumerate(p.z_grid)
        @printf "    z = %.2f:  %.2f | %.3f\n" z n_z[i] fertility_closed_form(z, w[1], τ[1], p)
    end
    println("\n  Generation   wage   time cost children per adult   population")
    for t in eachindex(years)
        @printf "  %10d %6.2f %11.2f %20.3f %12.3f\n" years[t] w[t] τ[t] fertility[t] population[t]
    end
    closed   = fertility_closed_form.(p.z_grid, w[1], τ[1], p)
    grid_gap = maximum(abs.(n_z .- closed))
    same_τ   = [t for t in 2:length(years) if τ[t] == τ[t-1]]
    @printf "\n  Fertility falls with productivity: %s (largest gap to the closed form %.3f, grid step %.2f)\n" (issorted(n_z; rev = true) && n_z[1] > n_z[end]) grid_gap step(range(p.n_min, p.n_max; length = p.N_n))
    @printf "  At an unchanged time cost, children per adult fall with each wage rise: %s\n" all(fertility[t] < fertility[t-1] for t in same_τ)
    @printf "  1960 rise in children per adult (imposed by the cut in the time cost): %.3f → %.3f\n" fertility[3] fertility[4]
end
