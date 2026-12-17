#########################################################
# Barro and Becker — balanced-growth steady state        #
#########################################################

# The dynasty's policy does not depend on `n̄`, which only rescales the measure. The caller first
# solves the dynastic value, then iterates generations with `forward!`, reading the population's
# growth `n̄` off each generation and renormalising, until the distribution of dynasties and the
# growth rate settle. The block is then solved at that `n̄`, where it conserves mass. The run
# checks the Euler equation's prediction for fertility, `n = (α(1+r))^(1/ε)`, and solves at a second
# interest rate: dearer future consumption raises fertility.

include("model.jl")

using Printf


"Iterate generations at the seated policy, returning the stationary distribution and its growth rate `n̄`."
function balanced_growth(hh, env; tol = 1e-10, max_gen = 5_000)
    Λ    = fill(1.0 / prod(layout_size(start_layout(hh))), layout_size(start_layout(hh)))
    nbar = env.nbar
    for _ in 1:max_gen
        Λ_next = copy(forward!(hh, Λ))
        compute_moments!(hh, Λ, env)
        mass   = moments(hh).mass_out
        nbar   = env.nbar * mass
        Λ_next ./= mass
        done   = maximum(abs.(Λ_next .- Λ)) < tol
        Λ      = Λ_next
        done && break
    end
    return Λ, nbar
end

"Solve the Barro–Becker dynasty at its balanced growth rate."
function barro_becker_steady_state(p = barro_becker_params)
    hh   = barro_becker_household(p)
    env0 = barro_becker_env(1.0, p)
    vfi  = solve_vfi_steady_state_given_env!(hh, env0)
    Λ, nbar = balanced_growth(hh, env0)
    res  = solve_steady_state_given_env!(hh, barro_becker_env(nbar, p); V_init = vfi.V, Λ_init = Λ)
    return (; res, nbar, p)
end

function report(sol)
    (; res, nbar, p) = sol
    m = res.moments
    n_grid_step = (p.n_max - p.n_min) / (p.N_n - 1)
    @printf "Barro–Becker at r = %.2f (α = %.2f, ε = %.2f, σ = %.2f, θ = %.2f)\n" p.r p.α p.ε p.σ p.θ
    @printf "  ΣΛ                       = %.6f\n" sum(res.Λ)
    @printf "  V finite everywhere      = %s\n" all(isfinite, res.V)
    @printf "  population growth n̄      = %.4f   births per adult = %.4f\n" nbar m.births
    @printf "  Euler fertility          = %.4f   (grid step %.3f)\n" euler_fertility(p) n_grid_step
    @printf "  mean inherited wealth    = %.4f\n" m.mean_b
    return abs(m.births - euler_fertility(p)) <= n_grid_step
end


if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Barro–Becker dynasty…")
    @time base = barro_becker_steady_state()
    ok_base = report(base)
    high = barro_becker_steady_state(BarroBeckerParams(r = 1.9))
    ok_high = report(high)
    @printf "\nFertility matches the Euler equation within a grid step: %s\n" ok_base && ok_high
    @printf "Fertility rises with the interest rate: %s (%.3f → %.3f)\n" high.nbar > base.nbar base.nbar high.nbar
end
