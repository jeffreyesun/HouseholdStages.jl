######################################################################
# Lise (2013) — steady state                                           #
######################################################################
#
# Partial equilibrium at a fixed interest rate and offer distribution: one stationary V/Λ solve.
# The properties checked are the paper's: wealth rises with the wage rung (workers high on the
# ladder save against the fall a separation brings), and the reservation wage of the unemployed
# rises with their wealth.

include("model.jl")

using Printf

"""
The reservation wage of an unemployed worker at each wealth level: the lowest offer it takes, read
off the block's seated `choose_rung` policy (the `Choose` stage's chosen wage). `Inf` where no offer
is taken.
"""
function reservation_wages(hh, p = lise_params)
    wages, _ = offer_grid(p)
    rungs_p  = rungs(p)
    dest = policies(hh).choose_rung                              # (wealth, rung, offer)
    map(axes(dest, 1)) do i
        k = findfirst(k -> dest[i, 1, k] == rungs_p[k], 2:p.N_w + 1)
        isnothing(k) ? Inf : wages[k]
    end
end

"""
Solve the Lise worker block and report unemployment, wealth by wage tercile and the reservation
wage by wealth.
"""
function lise_steady_state(p = lise_params; verbosity = 1)
    hh  = lise_household(p)
    res = solve_steady_state_given_env!(hh, (;))
    m   = res.moments

    a_grid  = collect(axisvalues(GriddedContinuous(0.0, p.a_max, p.N_a; spacing = :log)))
    mass    = vec(m.mass_by_rung)
    wealth  = vec(m.wealth_by_rung)
    emp     = 2:p.N_w + 1
    cdf     = cumsum(mass[emp]) ./ sum(mass[emp])
    terc    = [cdf .<= 1/3, 1/3 .< cdf .<= 2/3, cdf .> 2/3]
    by_terc = [sum(wealth[emp][t]) / sum(mass[emp][t]) for t in terc]
    wealth_u = wealth[1] / mass[1]
    res_w   = reservation_wages(hh, p)
    shown   = [findfirst(>=(a), a_grid) for a in (0.0, 1.0, 3.0, 10.0, 25.0)]
    a_cdf   = cumsum(m.wealth_marg)
    support = 1:findfirst(>=(0.999), a_cdf)                  # wealth levels holding 99.9% of mass
    res_rising = issorted(res_w[support])

    if verbosity > 0
        @printf "Lise on-the-job search with saving (β = %.2f, σ = %.1f, r = %.3f, b = %.2f, δ = %.2f, λ0 = %.2f, λ1 = %.2f)\n" p.β p.σ p.r p.b p.δ p.λ0 p.λ1
        @printf "  VFI iters = %d, Λ iters = %d\n" res.history.vfi_iters res.history.lambda_iters
        @printf "  V finite everywhere = %s\n" all(isfinite, res.V)
        @printf "  ΣΛ                  = %.8f\n" sum(res.Λ)
        @printf "  unemployment        = %.4f\n" m.unemployment
        @printf "  mean wealth         = %.4f\n" m.mean_wealth
        @printf "  mean wealth: unemployed %.4f; employed by wage tercile [%s]\n" wealth_u join((@sprintf("%.4f", x) for x in by_terc), ", ")
        println("  reservation wage of the unemployed by wealth:")
        for i in shown
            @printf "    a = %6.2f: %.4f\n" a_grid[i] res_w[i]
        end
        @printf "  wealth rises with the wage tercile   = %s\n" issorted(by_terc)
        @printf "  reservation wage rises with wealth   = %s  (a ≤ %.2f, 99.9%% of mass)\n" res_rising a_grid[last(support)]
    end
    return (; V = res.V, Λ = res.Λ, m, by_terc, wealth_u, res_w, res_rising)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the Lise on-the-job search and saving steady state…")
    @time res = lise_steady_state()
    @assert abs(sum(res.Λ) - 1) < 1e-6 "stationary mass leaked"
    @assert issorted(res.by_terc) "wealth does not rise with the wage"
    @assert res.res_rising "reservation wage does not rise with wealth"
end
