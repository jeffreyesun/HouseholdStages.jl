################################################################
# Daruich — stationary dynasty with and without a public program #
################################################################

# The dynasty is a stationary problem at fixed `r` and `w`; the caller balances the government's
# budget, setting the labor tax to `τ = g / E[w·h]` by a damped fixed point. The run compares the
# economy without a program to one with a program reaching every child: mean human capital,
# parents' own investment, which the program crowds in, intergenerational persistence, the
# slope of `log E[h' | h]` on `log h` across parents, and the program's effect on mean child human
# capital for one generation of no-program parents against its effect in the new steady state.

include("model.jl")

using Printf


"""The intergenerational elasticity: the slope of `log E[h' | h]` on `log h`, weighted by the
stationary distribution of parents; `Eh_child` and `h_mass` are the block's `at_start` moments on
`grow`, paired with the measure entering it on the final sweep."""
function intergenerational_elasticity(res, p)
    hgrid  = skill_grid(p)
    m      = res.moments
    weight = m.h_mass
    Eh     = [weight[ih] > 1e-10 ? m.Eh_child[ih] / weight[ih] : 1.0 for ih in eachindex(hgrid)]
    keep = weight .> 1e-10                                     # nodes the stationary dynasties reach
    x, y, weight = log.(hgrid[keep]), log.(Eh[keep]), weight[keep]
    x̄, ȳ = sum(weight .* x) / sum(weight), sum(weight .* y) / sum(weight)
    return sum(weight .* (x .- x̄) .* (y .- ȳ)) / sum(weight .* (x .- x̄) .^ 2)
end

"Solve the Daruich dynasty with its labor tax balancing the program's budget."
function daruich_steady_state(p = daruich_params; tol = 1e-7, max_iter = 100)
    hh  = daruich_household(p)
    τ   = 0.0
    res = solve_steady_state_given_env!(hh, daruich_env(τ, p))
    for _ in 1:max_iter
        τ_new = p.g / res.moments.earnings
        abs(τ_new - τ) < tol && break
        τ   = 0.5 * τ + 0.5 * τ_new
        res = solve_steady_state_given_env!(hh, daruich_env(τ, p); V_init = res.V, Λ_init = res.Λ)
    end
    ige = intergenerational_elasticity(res, p)
    return (; hh, res, τ, ige, p)
end

"Mean child human capital when the parents `Λ` face the solved block `hh` for one generation: one push of `Λ` through the block, its `mean_h` moment paired on that push."
function one_generation_mean_h(hh, Λ, env)
    forward!(hh, Λ)
    compute_moments!(hh, Λ, env)
    return moments(hh).mean_h
end

function report(sol, label)
    (; res, τ, ige, p) = sol
    m = res.moments
    @printf "%s (g = %.2f)\n" label p.g
    @printf "  ΣΛ                           = %.6f\n" sum(res.Λ)
    @printf "  labor tax τ                  = %.4f\n" τ
    @printf "  mean private investment      = %.4f\n" m.private_investment
    @printf "  mean human capital           = %.4f\n" m.mean_h
    @printf "  mean wealth (bequest)        = %.4f\n" m.mean_wealth
    @printf "  intergenerational elasticity = %.3f\n" ige
end


if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Daruich dynasty with and without a public program…")
    @time none = daruich_steady_state()
    program = daruich_steady_state(DaruichParams(g = 0.2))
    report(none, "No program")
    report(program, "Public early-childhood program")
    @printf "\nThe program raises mean human capital: %s (%.4f → %.4f)\n" program.res.moments.mean_h > none.res.moments.mean_h + 1e-6 none.res.moments.mean_h program.res.moments.mean_h
    @printf "Parents invest more of their own (crowding in): %s (%.4f → %.4f)\n" program.res.moments.private_investment > none.res.moments.private_investment + 1e-6 none.res.moments.private_investment program.res.moments.private_investment
    @printf "Intergenerational elasticity: %.3f → %.3f\n" none.ige program.ige
    h0       = none.res.moments.mean_h
    h_one    = one_generation_mean_h(program.hh, none.res.Λ, daruich_env(program.τ, program.p))
    h_long   = program.res.moments.mean_h
    @printf "\nMean child human capital, no-program parents facing the program for one generation: %.4f (gain %.4f)\n" h_one h_one - h0
    @printf "Mean child human capital in the program's stationary distribution: %.4f (gain %.4f)\n" h_long h_long - h0
    @printf "Long-run gain / one-generation gain = %.2f\n" (h_long - h0) / (h_one - h0)
end
