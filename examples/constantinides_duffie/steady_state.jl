######################################################################
# Constantinides–Duffie steady state — the household at given prices #
######################################################################

# The prices are inputs, so the outer loop is a single inner V/Λ solve. The checks are the paper's
# no-trade result: at the prices the dispersion y was built for, the Euler equations hold at zero net
# saving on the block's own nodes, the household at m = 1 consumes its income and saves nothing, and
# the stationary distribution of cash on hand is the point mass there. A second Λ solve from a
# cross-section holding three years' income in net wealth shows the ratio returning to it.

include("model.jl")

using Printf

"The Euler residuals `E[β(gψ)^{−α}·R] − 1` of the bond and the stock at no trade, over the draw's nodes."
function no_trade_euler(p = constantinides_duffie_params)
    (; state, weight, growth) = draw_nodes(p)
    mrs = p.β .* weight .* growth .^ (-p.α)
    return (bond = sum(mrs) * p.R_f - 1, stock = sum(mrs .* p.R_s[state]) - 1)
end

"A cross-section with all its mass at the cash-on-hand node nearest `m`."
function mass_at(hh, m)
    Λ = zeros(layout_size(start_layout(hh)))
    Λ[argmin(abs.(axis_grid(start_layout(hh), :wealth) .- m))] = 1.0
    return Λ
end

"""
Solve the household block at the given prices and report the implied income dispersion, the
no-trade Euler residuals, the policy at m = 1, the stationary distribution's mass there, and the
iterations a cross-section starting at m = 4 takes to reach it.
"""
function constantinides_duffie_steady_state(p = constantinides_duffie_params; verbosity = 1)
    hh   = constantinides_duffie_household(p)
    env  = constantinides_duffie_env(p)
    res  = solve_steady_state_given_env!(hh, env)
    m    = res.moments
    grid = axis_grid(start_layout(hh), :wealth)
    i1   = findfirst(==(1.0), grid)
    c1   = m.consumption[i1] / m.mass[i1]
    rich = solve_lambda_steady_state_given_env!(hh; Λ_init = mass_at(hh, 4.0))
    euler = no_trade_euler(p)

    if verbosity > 0
        @printf "Constantinides–Duffie household (α = %.1f, β = %.2f, R_f = %.2f, R_s = %s, g = %s)\n" p.α p.β p.R_f p.R_s p.g
        @printf "  income dispersion y by state: %s;  equity premium %.4f\n" round.(sqrt.(income_variance(p)); digits = 4) p.π' * p.R_s - p.R_f
        @printf "  no-trade Euler residuals: bond %.2e, stock %.2e\n" euler.bond euler.stock
        @printf "  ΣΛ = %.10f;  mass at m = 1: %.6f;  mean m = %.6f\n" sum(res.Λ) m.mass[i1] m.mean_m
        @printf "  at m = 1: consumption %.6f, net saving %.6f\n" c1 1 - c1
        @printf "  VFI iters = %d, Λ iters = %d from uniform, %d from m = 4 (mass at m = 1: %.6f)\n" res.history.vfi_iters res.history.lambda_iters rich.iters rich.Λ[i1]
    end
    return (; V = res.V, Λ = res.Λ, mass_at_one = m.mass[i1], consumption_at_one = c1, euler, history = res.history)
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Constantinides–Duffie household at the given prices…")
    @time constantinides_duffie_steady_state()
end
