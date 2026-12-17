##############################################################################
# Epstein and Zin (1989) — the decision side, against the closed form        #
##############################################################################

# Not a steady state, though the file keeps the examples' name: log wealth is a random walk, so wealth
# has no stationary distribution, and normalised by wealth the agent has no state. The driver iterates
# the Bellman equation (5.3) by hand, each part's `backward!` with the certainty equivalent's
# transforms between them, compares the policy and value with the paper's J = A·x across risk
# aversion at a fixed elasticity of substitution, and pushes a unit mass through each part's
# `forward!`.

include("model.jl")

using Printf


# Solving the agent's problem #
#-----------------------------#

"""
Iterate J ↦ [c^ρ + β·μ(J')^ρ]^{1/ρ} from J = x until the largest relative change is below `tol`:
`invest` takes E[J'^α]/α back to savings, maximised over the share, and `save` takes μ^ρ/ρ back to
cash on hand.
"""
function solve_epstein_zin(hh, p; tol = 1e-10, maxiter = 5000)
    xs = axis_grid(start_layout(hh.save), :wealth)
    J  = reshape(copy(xs), :, 1, 1)
    iterations = maxiter
    for it in 1:maxiter
        M  = copy(backward!(hh.invest, certainty_argument(J, xs, p), NamedTuple()))
        Jn = recursive_value(copy(backward!(hh.save, continuation(M, p), NamedTuple())), p)
        gap = maximum(abs.(Jn .- J) ./ J)
        J = Jn
        gap < tol && (iterations = it; break)
    end
    return (; xs, J = vec(J), iterations)
end

"Consumption on the cash grid and the share chosen on the savings grid at the policy last solved."
function policies(hh, p)
    xs = axis_grid(start_layout(hh.save), :wealth)
    s  = vec(persisted(components(hh.save)[1]).destinations)
    pick   = components(hh.invest)[1]
    shares = axis_grid(end_layout(pick), :share)
    return (; c = xs .- s, saved = axis_grid(start_layout(hh.invest), :wealth),
              share = shares[vec(persisted(pick).destinations)])
end

"""
Push a unit mass at the cash node nearest `x0` through `save` and `invest`: the mass after each, and
next period's mean wealth pushed and by the true law, Σ_s Λ(s)·s·E[ω(s)'r].
"""
function push_mass(hh, p, share; x0 = 10.0)
    xs = axis_grid(start_layout(hh.save), :wealth)
    Λ0 = zeros(length(xs), 1, 1)
    Λ0[argmin(abs.(xs .- x0))] = 1.0
    Λ1 = copy(forward!(hh.save, Λ0))
    Λ2 = copy(forward!(hh.invest, Λ1))
    ss = axis_grid(start_layout(hh.invest), :wealth)
    ER = [sum(p.p .* portfolio_return.(p, ω, p.r)) for ω in share]
    return (; saved = sum(Λ1), next = sum(Λ2), mean_pushed = sum(vec(Λ2) .* xs),
              mean_true = sum(vec(Λ1) .* ss .* ER))
end

"The contiguous run of nodes around `x0` where `ok` holds, as its end points on `xs`."
function run_around(ok, xs, x0)
    i = argmin(abs.(xs .- x0))
    lo, hi = i, i
    while lo > 1 && ok[lo - 1]; lo -= 1; end
    while hi < length(xs) && ok[hi + 1]; hi += 1; end
    return ok[i] ? (xs[lo], xs[hi]) : (NaN, NaN)
end


# One risk aversion #
#-------------------#

"""
Solve the block at risk aversion 1 − α and compare it with the closed form on wealth in `band`: the
consumption rate's and the share's ranges and largest gaps, the largest relative gap of J/x from A,
the runs of nodes where c/x is within 5e-3 of a and the share within 1e-3 of ω*, and the pushed mass.
"""
function solve_alpha(p; band = (1.0, 100.0))
    hh  = epstein_zin_household(p)
    cf  = closed_form(p)
    sol = solve_epstein_zin(hh, p)
    (; c, saved, share) = policies(hh, p)
    xs  = sol.xs
    inx = findall(x -> band[1] <= x <= band[2], xs)
    ins = findall(x -> band[1] <= x <= band[2], saved)
    rate = c ./ xs
    return (; α = p.α, cf..., sol.iterations,
              rate_range  = extrema(rate[inx]), rate_gap = maximum(abs.(rate[inx] .- cf.a)),
              share_range = extrema(share[ins]), share_gap = maximum(abs.(share[ins] .- cf.share)),
              value_gap   = maximum(abs.(sol.J[inx] ./ xs[inx] ./ cf.A .- 1)),
              rate_run    = run_around(abs.(rate .- cf.a) .< 5e-3, xs, 10.0),
              share_run   = run_around(abs.(share .- cf.share) .< 1e-3, saved, 10.0),
              push_mass(hh, p, share)...)
end


# Driver #
#--------#

"""
Solve the block at relative risk aversion 3, 5 and 10 with the elasticity of substitution fixed at
0.5, and print each against the paper's closed form.
"""
function epstein_zin_example(p = epstein_zin_params; αs = (-2.0, -4.0, -9.0), verbosity::Int = 1)
    rows = [solve_alpha(with_alpha(p, α)) for α in αs]
    if verbosity > 0
        @printf("Epstein–Zin, i.i.d. returns: EIS %.2f, β = %.2f, R_f = %.3f, r = %s; %d wealth nodes, %d shares\n",
                1 / (1 - p.ρ), p.β, p.R_f, string(p.r), p.N_x, p.N_share)
        println("on wealth in [1, 100]:")
        println("  RRA   passes   a          c/x min    c/x max    gap       ω*        share min  share max  gap       J/x gap")
        for r in rows
            @printf("  %-4g  %6d   %.6f   %.6f   %.6f   %.1e   %.5f   %.4f     %.4f     %.1e   %.1e\n", 1 - r.α,
                    r.iterations, r.a, r.rate_range..., r.rate_gap, r.share, r.share_range..., r.share_gap, r.value_gap)
        end
        println("runs of nodes around wealth 10 within tolerance, and a unit mass at wealth 10 pushed one period:")
        println("  RRA   c/x within 5e-3      share within 1e-3    mass saved          mass next           mean x' pushed   by the law")
        for r in rows
            @printf("  %-4g  [%.3f, %7.2f]   [%.3f, %7.2f]   %.15f   %.15f   %.10f     %.10f\n", 1 - r.α,
                    r.rate_run..., r.share_run..., r.saved, r.next, r.mean_pushed, r.mean_true)
        end
    end
    return rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    epstein_zin_example()
end
