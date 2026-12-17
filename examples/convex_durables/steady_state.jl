##################################################################
# Durable goods with convex adjustment costs — steady state (PE) #
##################################################################

# The liquid return and the wage are exogenous, so the outer loop is one stationary
# V/Λ solve. Beside the moments the driver checks the two properties the model is
# known for: the durable rises with income, and the durable adjusts partially —
# at liquid wealth ample enough that affordability does not bind, the chosen `d'`
# leans on the current `d` more, and moves less from a zero stock, when the
# adjustment cost is larger. See `model.jl`.

include("model.jl")

using Printf

"""
One period of the solved block from `Λ`, its moments paired on that sweep: the population at the
next period boundary and the block's moments.
"""
function sweep!(hh, Λ, env)
    Λ_next = copy(forward!(hh, Λ))
    compute_moments!(hh, Λ, env)
    return (; Λ_next, m = moments(hh))
end

"""
Move every household's durable to zero, keeping its liquid wealth and income, then
push the distribution forward `T` periods through the solved block. Returns the
share of the initial durable gap `target − mean_d_t` still open after each period;
the initial gap is `target`, every durable being zero.
"""
function durable_gap_path(hh, Λ_ss, env, target; T = 6)
    Λ  = zero(Λ_ss)
    Λ[:, 1:1, :, :] .= sum(Λ_ss; dims = 2)                 # all durable mass onto d = 0
    return map(1:T) do _
        (; Λ_next, m) = sweep!(hh, Λ, env)
        Λ = Λ_next
        (target - m.mean_durable / sum(m.mass_by_income)) / target
    end
end

"""
The durable policy at liquid node `ib` and middle income: push a unit mass at each
`(liquid, durable)` node forward one period and read next period's durable among those
whose income stays in the middle state. Returns `d'` per durable node and the largest
outlay `i + φ·i²` as a share of that liquid wealth.
"""
function durable_policy(hh, Λ_ss, env, b_grid, d_grid, ib, p)
    d_next = map(eachindex(d_grid)) do k
        Λ0 = zero(Λ_ss)
        Λ0[ib, k, 2, 1] = 1.0
        (; m) = sweep!(hh, Λ0, env)
        m.durable_by_income[2] / m.mass_by_income[2]
    end
    outlay_share = maximum(durable_outlay.(d_next, d_grid, p)) / b_grid[ib]
    return d_next, outlay_share
end

"""
Solve the convex-durables steady state at the exogenous prices and report mass,
mean liquid wealth and durable, the durable share of wealth, the mean durable by
income state, and the open share of a durable gap period by period.
"""
function convex_durables_steady_state(p = convex_durables_params; verbosity = 1)
    hh  = convex_durables_household(p)
    env = convex_durables_env(p)
    res = solve_steady_state_given_env!(hh, env)
    (; Λ, history) = res
    m   = res.moments

    cells  = cell_array(end_layout(hh))                    # axes (liquid, durable, income, d_choice)
    d_vals = getfield.(cells, :durable)
    d_by_y = m.durable_by_income ./ m.mass_by_income
    share  = m.mean_durable / (m.mean_durable + m.mean_liquid)
    on_top = m.top_durable_mass
    gaps   = durable_gap_path(hh, Λ, env, m.mean_durable)
    b_grid = getfield.(cells[:, 1, 1, 1], :liquid)
    d_grid = d_vals[1, :, 1, 1]
    ib     = argmin(abs.(b_grid .- 10.0))                  # ample liquid wealth
    d_next, outlay_share = durable_policy(hh, Λ, env, b_grid, d_grid, ib, p)
    k_hi   = argmin(abs.(d_grid .- 3.5))
    slope  = (d_next[k_hi] - d_next[1]) / d_grid[k_hi]    # pass-through of d into d'

    if verbosity > 0
        @printf "Convex durables (β = %.2f, σ = %.1f, α = %.2f, δ = %.2f, φ = %.2f, r = %.3f)\n" p.β p.σ p.α p.δ p.φ p.r
        @printf "  VFI iters = %d, Λ iters = %d\n" history.vfi_iters history.lambda_iters
        @printf "  ΣΛ (mass conserved)    = %.8f\n" sum(Λ)
        @printf "  mean liquid            = %.4f\n" m.mean_liquid
        @printf "  mean durable           = %.4f\n" m.mean_durable
        @printf "  durable share of wealth = %.4f\n" share
        @printf "  mass at top durable node = %.2e\n" on_top
        @printf "  mean durable by income = [%s]\n" join((@sprintf("%.3f", x) for x in d_by_y), ", ")
        @printf "  durable rising in income = %s\n" issorted(d_by_y)
        @printf "  policy at liquid b = %.2f, middle income (d → d'): %s\n" b_grid[ib] join((@sprintf("%.2f→%.2f", d_grid[k], d_next[k]) for k in 1:4:length(d_grid)), " ")
        @printf "  d'(0) = %.3f, slope of d' in d over [0, %.2f] = %.3f (1−δ = %.2f), largest outlay / b = %.3f\n" d_next[1] d_grid[k_hi] slope (1 - p.δ) outlay_share
        @printf "  open share of durable gap, t = 1..%d: [%s]\n" length(gaps) join((@sprintf("%.3f", g) for g in gaps), ", ")
    end
    return (; Λ, m, share, d_by_y, gaps, d_next, slope, history)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving convex-durables steady state…")
    @time base = convex_durables_steady_state()
    println("\nSame household, adjustment cost φ = 0.1:")
    @time cheap = convex_durables_steady_state(ConvexDurablesParams(φ = 0.1))
    @printf "\nAt ample liquid wealth: d'(0) φ = %.1f → %.3f, φ = 0.1 → %.3f; slope of d' in d φ = %.1f → %.3f, φ = 0.1 → %.3f (larger cost, more partial adjustment: %s)\n" convex_durables_params.φ base.d_next[1] cheap.d_next[1] convex_durables_params.φ base.slope cheap.slope (base.d_next[1] < cheap.d_next[1] && base.slope > cheap.slope)
    @printf "Gap open after one period from a zero durable: φ = %.1f → %.3f, φ = 0.1 → %.3f\n" convex_durables_params.φ base.gaps[1] cheap.gaps[1]
end
