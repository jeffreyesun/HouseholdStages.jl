######################################################################
# Jones and Schoonbroodt (2010) — balanced-growth steady state        #
######################################################################

# The dynastic value does not depend on the mean birth rate `n̄`, so `V` is solved once. The caller
# then runs generations forward: each generation's births, read off the mass the chain returns, set
# the `n̄` the next generation is scaled by, until the distribution of adults over assets and the
# birth rate are both stationary. A final `solve_steady_state_given_env!` at that `n̄` gives the
# moments. Prices are fixed (partial equilibrium). The checks are the Barro–Becker comparative
# statics: fertility rises with the interest rate and falls with wage growth, and the steady state
# sits at the Euler fertility `(β (1+r) (1+g)^{-σ})^{1/ε}` and the bequest its first-order condition gives.

include("model.jl")

using Printf

"Run generations forward from a uniform distribution, updating `n̄` from each generation's births."
function iterate_generations(hh, V, p; tol = 1e-10, maxgen = 5_000)
    Λ, nbar = masses(uniform_distribution(start_layout(hh))), 1.0
    for gen in 1:maxgen
        env   = (; r = p.r, w = p.w, nbar)
        backward!(hh, V, env)
        Λ′    = copy(forward!(hh, Λ))
        compute_moments!(hh, Λ, env)
        births = moments(hh).births_mass                   # this generation's births per adult, over n̄
        nbar  *= births
        Λ′   ./= births
        maximum(abs, Λ′ .- Λ) < tol && abs(births - 1) < tol && return (; Λ = Λ′, nbar, gen)
        Λ = Λ′
    end
    error("iterate_generations: no stationary birth rate after $maxgen generations")
end

"Children chosen by an adult at each asset level: the mass one adult leaves, times `n̄`."
function fertility_policy(hh, nbar, sz)
    return map(1:sz[1]) do i
        δ = zeros(sz); δ[i, 1] = 1.0
        nbar * sum(forward!(hh, δ))
    end
end

"""
Solve the dynasty at the prices in `p`: `V`, the stationary birth rate and asset distribution, the
moments, and the fertility policy by assets.
"""
function jones_schoonbroodt_steady_state(p = jones_schoonbroodt_params; verbosity = 1)
    hh   = jones_schoonbroodt_household(p)
    V    = solve_vfi_steady_state_given_env!(hh, (; r = p.r, w = p.w, nbar = 1.0)).V
    gens = iterate_generations(hh, V, p)
    env  = (; r = p.r, w = p.w, nbar = gens.nbar)
    res  = solve_steady_state_given_env!(hh, env; V_init = V, Λ_init = gens.Λ)
    m    = res.moments

    backward!(hh, res.V, env)
    sz    = layout_size(start_layout(hh))
    kgrid = collect(axisvalues(GriddedContinuous(0.0, p.k_max, p.N_k; spacing = :log)))
    npol  = fertility_policy(hh, gens.nbar, sz)
    kmean = m.mean_k

    if verbosity > 0
        @printf "Jones–Schoonbroodt dynasty (σ = %.2f, β = %.2f, ε = %.2f, r = %.2f, g = %.2f, θ = %.2f)\n" p.σ p.β p.ε p.r p.g p.θ
        @printf "  mass(Λ)                     = %.6f\n" sum(res.Λ)
        @printf "  generations to stationarity = %d\n" gens.gen
        @printf "  birth rate n̄                = %.4f   (mean_n moment %.4f, Euler n* %.4f)\n" gens.nbar m.mean_n euler_fertility(p)
        @printf "  mean assets per adult k     = %.4f   (first-order condition k* %.4f)\n" kmean euler_bequest(p)
        @printf "  mean consumption            = %.4f\n" m.mean_c
        idx = [argmin(abs.(kgrid .- k)) for k in (1.0, 2.5, 4.0)]
        @printf "  n(k) at k = %.2f / %.2f / %.2f = %.3f / %.3f / %.3f\n" kgrid[idx]... npol[idx]...
    end
    return (; V = res.V, Λ = res.Λ, nbar = gens.nbar, mean_k = kmean, mean_c = m.mean_c, npol, kgrid)
end

"Steady-state birth rate at each interest rate and at each wage growth rate."
function fertility_comparative_statics(p = jones_schoonbroodt_params;
                                       rs = (0.9, 1.09, 1.3), gs = (0.0, 0.2, 0.4))
    by_r = [jones_schoonbroodt_steady_state(JonesSchoonbroodtParams(; r); verbosity = 0).nbar for r in rs]
    by_g = [jones_schoonbroodt_steady_state(JonesSchoonbroodtParams(; g); verbosity = 0).nbar for g in gs]
    euler_r = [euler_fertility(JonesSchoonbroodtParams(; r)) for r in rs]
    euler_g = [euler_fertility(JonesSchoonbroodtParams(; g)) for g in gs]
    println("Fertility comparative statics")
    for (r, n, e) in zip(rs, by_r, euler_r)
        @printf "  r = %.2f   n̄ = %.4f   (Euler n* %.4f)\n" r n e
    end
    for (g, n, e) in zip(gs, by_g, euler_g)
        @printf "  g = %.2f   n̄ = %.4f   (Euler n* %.4f)\n" g n e
    end
    @printf "  fertility rises with r       = %s\n" issorted(by_r)
    @printf "  fertility falls with growth  = %s\n" issorted(by_g; rev = true)
    return (; by_r, by_g)
end


if abspath(PROGRAM_FILE) == @__FILE__
    @time jones_schoonbroodt_steady_state()
    @time fertility_comparative_statics()
end
