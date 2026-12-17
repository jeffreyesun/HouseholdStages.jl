##############################################################################
# Luo (2008) — the inattentive consumer's value and consumption policy        #
##############################################################################

# Not a steady state, though the file keeps the examples' name: with βR = 1 the perceived state has a
# unit root and no stationary distribution, so the driver solves the block's decision side alone,
# by value iteration. It compares the value and the consumption policy with the paper's closed forms
# (its Appendix A and equation 2.17), away from the grid's ends. It then solves the block at full
# information, κ = ∞, and reads the utility cost of inattention off the two values at the same point,
# the paper's ΔJ, in dollars a quarter as in its Table 2. Last, it combines the policy's slope with the
# filter's gain to give consumption's delayed response to an income shock, the paper's equation 2.23.

include("model.jl")

using Printf

# Pischke's (1995) mean quarterly income in dollars, which `Ȳ` is in the bliss point's units.
const MEAN_INCOME_DOLLARS = 6929.0

"`p` with the fields in `kw` replaced."
with(p::LuoParams; kw...) = LuoParams(; (k => getfield(p, k) for k in fieldnames(LuoParams))..., kw...)

"""
The paper's closed form at the capacity in `p`: the policy's slope H₁ = (R − 1)/R and intercept
H₀ = Ȳ/R, and the value's coefficients B₀ + B₁Ŝ + B₂Ŝ² (its Appendix A).
"""
function closed_form(p)
    β, f = 1 / p.R, luo_filter(p)
    H1, H0 = (p.R - 1) / p.R, p.Ȳ / p.R
    B2 = -H1^2 / 2(1 - β)
    return (; H1, H0, B2, B1=H1 * (1 - H0) / (1 - β), B0=(H0 - H0^2 / 2 + β * B2 * f.innovation) / (1 - β))
end

"The utility cost of inattention at a point, J(S) − Ĵ(S) = (R² − 1)·Σ/2R, the paper's Section 4."
closed_ΔJ(p) = (p.R^2 - 1) * luo_filter(p).Σ / 2p.R

"A utility cost in dollars a quarter: annuitised, over the marginal utility at mean income, in Pischke's dollars."
dollars(ΔJ, p) = (p.R - 1) / p.R * ΔJ / (1 - p.Ȳ) * MEAN_INCOME_DOLLARS / p.Ȳ

"The slope and intercept of the least-squares line through `(x, y)`."
function fit_line(x, y)
    slope = sum((x .- sum(x) / length(x)) .* y) / sum((x .- sum(x) / length(x)) .^ 2)
    return slope, sum(y .- slope .* x) / length(x)
end

"""
Solve the Luo block's decision side at the capacity in `p` by value iteration from zero, and tabulate
the consumption policy. The interior is the band within `band` of mean income, away from the ends.
"""
function luo_decision(p=luo_params; band=10.0)
    hh = luo_household(p)
    vfi = solve_vfi_steady_state_given_env!(hh, (;); tol=1e-11, maxiter=20_000)
    compute_moments!(hh, zeros(layout_size(start_layout(hh))))      # a policy is unweighted: no distribution
    grid = collect(axis_grid(start_layout(hh), :perceived))
    at_Ȳ = argmin(abs.(grid .- p.Ȳ))
    return (; vfi.V, C=policies(hh).consumption, grid, vfi.iters, at_Ȳ,
            interior=findall(s -> abs(s - p.Ȳ) <= band, grid))
end

"""
The Luo block's decision side at the capacity in `p`, checked against the paper's closed form: the
filter, the value and policy on the interior, the utility cost of inattention against the block at full
information, and consumption's response to an income shock.
"""
function luo_decision_side(p=luo_params; verbosity::Int=1)
    f, cf = luo_filter(p), closed_form(p)
    res = luo_decision(p)
    full = luo_decision(with(p; κ=Inf))
    (; V, C, grid, interior, at_Ȳ) = res
    V_cf = @. cf.B0 + cf.B1 * grid + cf.B2 * grid^2
    C_cf = @. cf.H0 + cf.H1 * grid
    slope, intercept = fit_line(grid[interior], C[interior])
    ΔJ = full.V[at_Ȳ] - V[at_Ȳ]
    ρ = (1 - f.θ) * p.R
    response = slope .* f.θ .* ρ .^ (0:4)                          # ΔC i quarters after a unit ζ
    if verbosity > 0
        @printf("Luo (2008): the inattentive permanent-income consumer, κ = %.2f bits a quarter\n", p.κ)
        @printf("  VFI iters = %d (full information %d); no distribution: Ŝ has a unit root\n", res.iters, full.iters)
        @printf("  gain θ                                  : %.4f\n", f.θ)
        @printf("  posterior variance Σ                    : %.5f\n", f.Σ)
        @printf("  signal noise variance                   : %.5f\n", f.noise)
        @printf("  innovation variance of Ŝ, Ψ − Σ         : %.5f   (full information %.5f)\n", f.innovation, p.ω^2)
        @printf("  On |Ŝ − Ȳ| ≤ 10, %d nodes                block      closed form\n", length(interior))
        @printf("    policy slope ∂C/∂Ŝ                    %.6f   %.6f\n", slope, cf.H1)
        @printf("    policy intercept                      %.6f   %.6f\n", intercept, cf.H0)
        @printf("    max |C − closed form|                 %.1e\n", maximum(abs.(C[interior] .- C_cf[interior])))
        @printf("    V at Ŝ = %.2f                          %.6f  %.6f\n", grid[at_Ȳ], V[at_Ȳ], V_cf[at_Ȳ])
        @printf("    max |V − closed form|                 %.1e\n", maximum(abs.(V[interior] .- V_cf[interior])))
        @printf("    |V − closed form| at Ŝ = %.2f          %.1e\n", grid[at_Ȳ], abs(V[at_Ȳ] - V_cf[at_Ȳ]))
        @printf("    |V − closed form| at Ŝ = %.2f, 10 from the top end  %.1e\n", grid[interior[end]],
                abs(V[interior[end]] - V_cf[interior[end]]))
        @printf("  Cost of inattention J(S) − Ĵ(S) at S = Ŝ = %.2f\n", grid[at_Ȳ])
        @printf("    in utility                            %.4e %.4e\n", ΔJ, closed_ΔJ(p))
        @printf("    in dollars a quarter                  %.3f      %.3f   (paper's Table 2: 0.12)\n",
                dollars(ΔJ, p), dollars(closed_ΔJ(p), p))
        @printf("  ΔC i quarters after a unit income shock, the block's slope times the filter's gain\n")
        @printf("    i = 0…4                               %s\n", join((@sprintf("%.5f", r) for r in response), "  "))
        @printf("    closed form θH₁[(1 − θ)R]^i            %s\n", join((@sprintf("%.5f", cf.H1 * f.θ * ρ^i) for i in 0:4), "  "))
        @printf("    long-run response, block               %.5f   (full information H₁ = %.5f)\n", slope * f.θ / (1 - ρ), cf.H1)
    end
    return (; V, C, grid, interior, ΔJ, slope, intercept, response)
end

"""
The paper's Table 2 at local risk aversion 4: the utility cost of inattention in dollars a quarter at
each capacity, from the block against the block at full information, and in closed form.
"""
function luo_cost_table(p=luo_params; κs=(0.3, 0.6, 1.0, 2.0, 3.0), verbosity::Int=1)
    full = luo_decision(with(p; κ=Inf))
    rows = map(κs) do κ
        q = with(p; κ)
        ΔJ = full.V[full.at_Ȳ] - luo_decision(q).V[full.at_Ȳ]
        (; κ, block=dollars(ΔJ, q), closed=dollars(closed_ΔJ(q), q))
    end
    if verbosity > 0
        paper = Dict(0.3 => 0.69, 0.6 => 0.27, 1.0 => 0.12, 2.0 => 0.02, 3.0 => 0.01)
        println("  Cost of inattention by capacity, dollars a quarter (paper's Table 2, γ = 4)")
        println("     κ bits    block     closed form   paper")
        for r in rows
            @printf("     %4.1f      %.4f    %.4f        %s\n", r.κ, r.block, r.closed, get(paper, r.κ, "–"))
        end
    end
    return rows
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    luo_decision_side()
    luo_cost_table()
end
