###################################################################
# Krusell, Mukoyama and Şahin (2010) — the stationary equilibrium #
###################################################################

# Three fixed points around the worker's block, those of the paper's Appendix B. At
# an interest rate r, the wage function ω is iterated with the values it is bargained
# against: each pass sweeps the worker and firm blocks back once at the current ω and
# re-bargains w at each coarse node a, maximising (W̃(w, a) − U(a))^γ·J̃(w, a)^(1−γ).
# Tightness is held at its calibrated θ = 1, and free entry backs out the vacancy
# cost ξ that makes a vacancy worth zero. The interest rate is bisected until the
# workers' savings equal the capital stock plus the value of the firms' equity.

include("model.jl")

using Printf


# Nash bargaining #
#-----------------#

"The central difference of the piecewise-linear interpolant of `ys` on `xs` at `x`, over ±`d`; unlike the interpolant's own slope it is continuous in `x`."
linear_slope(x, xs, ys; d=0.5) = (linear_interp(x + d, xs, ys) - linear_interp(x - d, xs, ys)) / 2d

"The worker's saving leaf and the firm's follow-the-worker leaf, whose start values are G and H."
saving_leaf(hh) = components(hh)[findfirst(c -> c isa ContinuousArgmaxStage, components(hh))]
follow_leaf(firm) = components(firm)[3]

"The employed saving policy on the cash grid, as the last backward sweep chose it."
employed_saving(hh) = persisted(saving_leaf(hh)).destinations[:, 2]

"""
What bargaining reads off the two blocks' last backward sweeps, all on the cash grid: the employed
worker's value G and the firm's continuation H at cash on hand, and the employed saving policy.
"""
bargaining_sides(hh, firm, r, p) =
    (; cash = axisvalues(kms_wealth_axis(p)), G = V_start_buffer(saving_leaf(hh))[:, 2],
       H = V_start_buffer(follow_leaf(firm)), saving = employed_saving(hh), kms_prices(r, p).y)

"""
The bargained wage at wealth `a`: the root in w of the Nash product's first-order condition
`γ·u′(c)·J̃ = (1 − γ)·(W̃ − U(a))·(1 − H′(x))`. Paid w, the worker holds cash x = a + w, so
W̃(w, a) = G(x) and J̃(w, a) = y − w + H(x); u′(c) is G′(x) by the envelope theorem.
"""
function bargain(a, U_a, sides, p)
    (; cash, G, H, saving, y) = sides
    function foc(w)
        x = a + w
        c = x - linear_interp(x, cash, saving)
        J̃ = y - w + linear_interp(x, cash, H)
        return p.γ * marginal(CRRA(p.ζ), c) * J̃ - (1 - p.γ) * (linear_interp(x, cash, G) - U_a) * (1 - linear_slope(x, cash, H))
    end
    lo, hi = p.h, y + maximum(H)
    for _ in 1:60
        mid = (lo + hi) / 2
        foc(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end


# The wage function at r #
#------------------------#

"The wage at every coarse node, bargained against the worker's value `V` and the blocks' last sweeps."
function bargained_wages(hh, firm, V, r, p)
    sides = bargaining_sides(hh, firm, r, p)
    nodes = wage_nodes(p)
    U     = linear_interp.(nodes, Ref(sides.cash), Ref(V[:, 1]))
    return bargain.(nodes, U, Ref(sides), p)
end

"""
The wage function at `r`, iterated jointly with the values it is bargained against: one backward
sweep of each block at the current ω, then ω moved a step `damping` toward its re-bargained values,
until all three settle. Solving W, U and J to convergence between bargains would not do: J is the
present value of future wages, so the bargain would overreact to it more than tenfold and diverge.
"""
function wage_fixed_point(hh, firm, r, ω, V, J, p; damping=0.2, tol=1e-7, maxiter=50_000)
    for _ in 1:maxiter
        V_new = copy(backward!(hh, V, kms_env(r, ω, p)))
        J_new = copy(backward!(firm, J, kms_firm_env(r, ω, employed_saving(hh), p)))
        ω_new = bargained_wages(hh, firm, V_new, r, p)
        gap   = max(maximum(abs.(V_new .- V)), maximum(abs.(J_new .- J)), maximum(abs.(ω_new .- ω)))
        V, J, ω = V_new, J_new, (1 - damping) .* ω .+ damping .* ω_new
        gap < tol && return (; ω, V, J)
    end
    error("wage_fixed_point: ω did not converge in $maxiter iterations")
end

"The worker block's stationary distribution and moments at the converged wages, and the firm's values."
function solve_blocks(hh, firm, r, eq, p)
    res = solve_steady_state_given_env!(hh, kms_env(r, eq.ω, p); V_init=eq.V, lambda_maxiter=200_000)
    J   = solve_vfi_steady_state_given_env!(firm, kms_firm_env(r, eq.ω, employed_saving(hh), p); V_init=eq.J).V
    return (; res, J)
end


# Free entry and the asset market #
#---------------------------------#

"""
The aggregates at `r`: the vacancy cost ξ at which free entry holds, ξ = λ_f·E[J(a′)]/(1 + r − δ)
over the unemployed's next-period wealth; dividends; the equity price d/(r − δ); and the
asset market's excess of savings over capital plus equity.
"""
function aggregates(hh, r, res, J, p)
    (; k̃, y, R) = kms_prices(r, p)
    (; unemployment, wage_bill, A) = res.moments
    Λ_pre  = Λ_end_buffer(components(hh)[end-1])       # wealth by employment before the transition
    ξ      = matching_rates(p.θ, p).λf / R * sum(Λ_pre[:, 1] .* J) / sum(Λ_pre[:, 1])
    v      = p.θ * unemployment
    d      = (1 - unemployment) * y - wage_bill - ξ * v
    equity = d / (r - p.δ)
    k̄      = (1 - unemployment) * k̃
    return (; ξ, v, d, equity, k̄, excess = A / R - k̄ - equity)
end


# Steady state #
#--------------#

"""
The stationary equilibrium at the calibrated tightness: r bisected on the asset market, the wage
function and the values bargained at each r from the last r's, the vacancy cost from free entry.
"""
function kms_steady_state(p = kms_params; tol=1e-9, verbosity=1)
    hh, firm   = kms_household(p), kms_filled_job(p)
    r_lo, r_hi = p.δ + 1e-4, p.δ + 1 / p.β - 1 - 1e-7
    eq = (; ω = fill(0.98 * kms_prices(r_hi, p).y, p.N_ω), V = copy(V_start_buffer(hh)), J = copy(V_start_buffer(firm)))
    local r, blocks, agg
    while r_hi - r_lo > tol
        r      = (r_lo + r_hi) / 2
        eq     = wage_fixed_point(hh, firm, r, eq.ω, eq.V, eq.J, p)
        blocks = solve_blocks(hh, firm, r, eq, p)
        agg    = aggregates(hh, r, blocks.res, blocks.J, p)
        agg.excess > 0 ? (r_hi = r) : (r_lo = r)
        verbosity > 1 && @printf "  r = %.8f   excess savings = %+.5f\n" r agg.excess
    end
    (; res, J) = blocks
    (; unemployment, wage_bill) = res.moments
    return (; r, eq.ω, agg..., u = unemployment, w̄ = wage_bill / (1 - unemployment), res.V, res.Λ, J)
end

"""
The paper's Figure 4 counterfactual: the stationary distribution of the worker block at the
equilibrium r with the wage fixed at its mean, so that saving no longer raises the wage.
"""
function flat_wage_distribution(ss, p = kms_params)
    env = kms_env(ss.r, fill(ss.w̄, p.N_ω), p)
    return solve_steady_state_given_env!(kms_household(p), env; vfi_maxiter=20_000, lambda_maxiter=200_000).Λ
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = kms_params
    @time ss = kms_steady_state(p)
    Λ_flat = flat_wage_distribution(ss, p)
    a  = axisvalues(kms_wealth_axis(p))
    ωa = wage_at.(a, Ref(kms_env(ss.r, ss.ω, p)))
    println("Krusell–Mukoyama–Şahin stationary equilibrium (log utility, θ = $(p.θ)):")
    @printf "  ΣΛ                     = %.6f\n" sum(ss.Λ)
    @printf "  r − δ                  = %.6f   (1/β − 1 = %.6f)\n" ss.r - p.δ 1 / p.β - 1
    @printf "  vacancy cost ξ         = %.4f\n" ss.ξ
    @printf "  u, v                   = %.4f, %.4f   (σ/(σ + λ_w) = %.4f)\n" ss.u ss.v p.σ / (p.σ + matching_rates(p.θ, p).λw)
    @printf "  capital k̄              = %.2f\n" ss.k̄
    @printf "  equity p, dividend d   = %.4f, %.5f\n" ss.equity ss.d
    @printf "  mean wage              = %.4f   (y = %.4f net of rent, h = %.2f)\n" ss.w̄ kms_prices(ss.r, p).y p.h
    @printf "  lowest wage paid       = %.4f   (mean/min %.4f)\n" minimum(ωa[ss.Λ[:, 2] .> 1e-10]) ss.w̄ / minimum(ωa[ss.Λ[:, 2] .> 1e-10])
    @printf "  ω at a = 0, 5, 25, 100 = %.4f, %.4f, %.4f, %.4f\n" wage_at.((0.0, 5.0, 25.0, 100.0), Ref(kms_env(ss.r, ss.ω, p)))...
    println("  wealth below 25, share of employed / unemployed:")
    @printf "    bargained wage       = %.4f / %.4f\n" sum(ss.Λ[a .< 25, 2]) / sum(ss.Λ[:, 2]) sum(ss.Λ[a .< 25, 1]) / sum(ss.Λ[:, 1])
    @printf "    flat wage            = %.4f / %.4f\n" sum(Λ_flat[a .< 25, 2]) / sum(Λ_flat[:, 2]) sum(Λ_flat[a .< 25, 1]) / sum(Λ_flat[:, 1])
end
