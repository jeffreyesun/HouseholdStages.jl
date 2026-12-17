##########################################################################
# CCNRR steady state — the loan-price schedule as the caller's fixed point #
##########################################################################

# guess q → solve the household V/Λ at env (; r, λ, q) → read the filing
# probability d(a, y, e) after the expense shock off the filing stage's
# `filing_choice` policy → reprice
# q'(a', y) = (1 − Σ_{y', e'} P[y, y'] π(e') d(a', y', e')) / (1 + r) on debt
# → damp → repeat.

include("model.jl")

using Printf


# The caller's side: filing decisions and break-even prices #
#-----------------------------------------------------------#

"""
The filing probability `d[ia, iy, ie]` of a good-standing household entering with `a = g[ia]` and
expense `e`: the expense moves it to `a − e`, split over the two bracketing grid nodes as the
forward step splits it (clamped at the grid ends), and it files at the nodes where the solve's
`filing_choice` policy chooses the flag.
"""
function filing_probability(res, built, p)
    g     = built.grid
    files = Float64.(res.policies.filing_choice[:, :, :, 1] .== 2)
    d     = similar(files)
    for (ie, e) in enumerate(p.e_grid), (ia, a) in enumerate(g)
        x = clamp(a - e, g[1], g[end])
        k = clamp(searchsortedlast(g, x), 1, length(g) - 1)
        w = (x - g[k]) / (g[k+1] - g[k])
        d[ia, :, ie] .= (1 - w) .* files[k, :, ie] .+ w .* files[k+1, :, ie]
    end
    return d
end

"Break-even loan prices `q[ia', iy]` given filing probabilities `d[ia', iy', ie']`; saving is risk-free."
function break_even_prices(d::AbstractArray{<:Real,3}, built, p)
    d_y = sum(d .* reshape(p.π_e, 1, 1, :); dims = 3)[:, :, 1]     # filing probability over e'
    q   = (1 .- d_y * transpose(built.P_y)) ./ (1 + p.r)
    q[built.grid .>= 0, :] .= 1 / (1 + p.r)
    return q
end


# Outer fixed point #
#-------------------#

"""
Solve the CCNRR steady state by damped iteration on the price schedule `q`, starting risk-free.
Returns the converged schedule, filing probabilities, the final solve and the built block.
"""
function ccnrr_steady_state(p = ccnrr_params; damping = 0.5, tol = 1e-6, max_iter = 200, verbosity = 1)
    built = ccnrr_household(p)
    q     = fill(1 / (1 + p.r), p.N_a, p.N_y)
    res, d, q_err, it = nothing, nothing, Inf, 0
    while it < max_iter
        env = ccnrr_env(q, p)
        res = isnothing(res) ? solve_steady_state_given_env!(built.hh, env) :
              solve_steady_state_given_env!(built.hh, env; V_init = res.V, Λ_init = res.Λ)
        d     = filing_probability(res, built, p)
        q_new = break_even_prices(d, built, p)
        q_err = maximum(abs.(q_new .- q))
        it   += 1
        verbosity > 1 && @printf "  iter %3d: max|Δq| = %.2e\n" it q_err
        q_err <= tol && break
        q .+= damping .* (q_new .- q)
    end
    q_err <= tol || @warn "price schedule not converged after $it iterations (max|Δq| = $q_err)"
    return (; q, d, res, built, iterations = it, converged = q_err <= tol)
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = ccnrr_params
    println("Solving the Chatterjee–Corbae–Nakajima–Ríos-Rull (2007) steady state…")
    @time out = ccnrr_steady_state(p; verbosity = 2)
    (; q, d, res, built) = out
    m, g, y = res.moments, built.grid, built.y_grid
    filing_rate = (m.flagged_after_filing - m.flagged) / (1 - m.flagged)

    @printf "\nprice schedule converged: %s (%d iterations)\n" out.converged out.iterations
    @printf "  ΣΛ                 = %.6f\n" sum(res.Λ)
    @printf "  mean assets        = %+.4f\n" m.mean_assets
    @printf "  share in debt      = %.4f\n" m.in_debt
    @printf "  mean debt          = %.4f   (share of mean income)\n" m.mean_debt
    @printf "  filing rate        = %.4f%%  (per period, among good standing)\n" 100 * filing_rate
    @printf "  share flagged      = %.4f\n" m.flagged

    # q falls with debt and with low income.
    println("\n  loan price q(a', y) and interest rate 1/q − 1:")
    @printf "    %8s" "a'"
    for iy in 1:p.N_y; @printf "   y=%.2f  " y[iy]; end
    println()
    for a_t in (-1.0, -0.8, -0.6, -0.4, -0.3, -0.2, -0.1, -0.05, 0.0)
        ia = argmin(abs.(g .- a_t))
        @printf "    %+8.3f" g[ia]
        for iy in 1:p.N_y
            @printf "  %.3f/%s" q[ia, iy] (q[ia, iy] > 1e-6 ? @sprintf("%3.0f%%", 100 * (1 / q[ia, iy] - 1)) : " ∞ ")
        end
        println()
    end

    # Debt is bounded by the schedule: no mass borrows where loans are (nearly) unpriced.
    Λ_good = dropdims(sum(res.Λ[:, :, :, 1]; dims = 3); dims = 3)
    deepest = maximum(ia -> sum(Λ_good[ia, :]) > 1e-10 ? -g[ia] : 0.0, 1:p.N_a)
    @printf "\n  deepest debt held  = %.3f   (grid floor %.3f)\n" deepest -p.a_min
    lim = [let k = findfirst(ia -> q[ia, iy] > 1e-3, 1:p.N_a); -g[k] end for iy in 1:p.N_y]
    @printf "  largest debt with q > 0.001, by income: %s\n" join((@sprintf("%.3f", l) for l in lim), ", ")
    @printf "  debt held within what lenders fund: %s\n" deepest <= maximum(lim)
    mono_a = all(all(diff(q[g .< 0, iy]) .>= -1e-12) for iy in 1:p.N_y)
    mono_y = all(q[ia, iy+1] >= q[ia, iy] - 1e-12 for ia in findall(<(0), g), iy in 1:p.N_y-1 if q[ia, iy] > 1e-3)
    @printf "  q nondecreasing in a' (less debt): %s;  in income where q > 0.001: %s\n" mono_a mono_y
end
