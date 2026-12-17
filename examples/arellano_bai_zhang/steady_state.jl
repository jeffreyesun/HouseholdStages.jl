######################################################################
# Arellano, Bai and Zhang — debt-price fixed point ⇄ the firm's block #
######################################################################

# The debt price `q(a', k', z)` is the lenders' break-even price given next period's default policy,
# which depends on `q`. The outer loop is a damped fixed point on the schedule: solve the block at
# `q`, read the default policy, reprice, damp, repeat. The default policy is the `default_choice`
# policy the solve returns, read on the good-standing slice. Financial development is the
# recovery share `ρ_rec`: the run solves two economies and compares leverage and spreads.

include("model.jl")

using Printf


# Default policy and repricing #
#------------------------------#

"`D[a, k, z]`: the share of a good-standing firm at `(a, k, z)` that defaults, read off the solve's `default_choice` policy."
default_policy(res) = Float64.(res.policies.default_choice[:, :, :, 1] .== 3)

"The lenders' break-even schedule `q[a', k', z]` given the default policy `D[a', k', z']`."
function reprice(D, built, p)
    (; grid, kgrid, P_z) = built
    q = fill(1 / (1 + p.rf), length(grid), length(kgrid), length(built.z_grid))
    for (ia, a) in enumerate(grid), (ik, k) in enumerate(kgrid)
        a < 0 || continue
        recovery = min(1.0, p.ρ_rec * (1 - p.δ) * k / -a)
        payoff   = (1 .- D[ia, ik, :]) .+ D[ia, ik, :] .* recovery       # per z'
        q[ia, ik, :] .= (P_z * payoff) ./ (1 + p.rf)
    end
    return q
end


# Outer fixed point #
#-------------------#

"Solve the firm block by a damped fixed point on the debt-price schedule."
function abz_steady_state(p = abz_params; update_speed = 0.5, tol = 1e-4, max_iter = 150)
    built = abz_firm(p)
    q     = fill(1 / (1 + p.rf), p.N_a, p.N_k, p.N_z)
    res, err, iters = nothing, Inf, 0
    while iters < max_iter
        res = isnothing(res) ? solve_steady_state_given_env!(built.hh, abz_env(q, p)) :
              solve_steady_state_given_env!(built.hh, abz_env(q, p); V_init = res.V, Λ_init = res.Λ)
        q_new = reprice(default_policy(res), built, p)
        err   = maximum(abs.(q_new .- q))
        iters += 1
        err <= tol && break
        q .+= update_speed .* (q_new .- q)
    end
    err <= tol || @warn "ABZ q fixed point stopped at q_err = $err after $iters iterations."
    return (; res, q, built, p, iters, err)
end

"The one-period spread in basis points at bond `a'` and capital `k'`, median productivity."
function spread_bps(sol, a, k)
    (; grid, kgrid) = sol.built
    ia, ik = argmin(abs.(grid .- a)), argmin(abs.(kgrid .- k))
    q = sol.q[ia, ik, cld(sol.p.N_z, 2)]
    return q > 1e-8 ? (1 / q - (1 + sol.p.rf)) * 1e4 : Inf
end

function report(sol, label)
    m = sol.res.moments
    @printf "%s (ρ_rec = %.2f): %d iterations, q_err = %.1e\n" label sol.p.ρ_rec sol.iters sol.err
    @printf "  ΣΛ              = %.6f\n" sum(sol.res.Λ)
    @printf "  mean capital    = %.4f\n" m.mean_k
    @printf "  mean debt       = %.4f   (leverage debt/k = %.3f)\n" m.mean_debt m.mean_debt / m.mean_k
    @printf "  default rate    = %.4f   excluded share = %.4f\n" m.default_mass / m.good_mass m.excluded
    println("  spread (bps) at median z, by debt and pledged capital k':")
    @printf "    %8s %10s %10s\n" "debt" "k'=1.0" "k'=3.0"
    for d in (0.5, 1.0, 1.5, 2.0)
        @printf "    %8.2f %10.1f %10.1f\n" d spread_bps(sol, -d, 1.0) spread_bps(sol, -d, 3.0)
    end
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving Arellano–Bai–Zhang firm block at two levels of creditor recovery…")
    @time low  = abz_steady_state(ABZParams(ρ_rec = 0.3))
    @time high = abz_steady_state(ABZParams(ρ_rec = 0.7))
    report(low, "Low financial development")
    report(high, "High financial development")
    lev(s) = s.res.moments.mean_debt / s.res.moments.mean_k
    debts  = 0.25:0.25:2.0
    rising = all(issorted([spread_bps(s, -d, 1.0) for d in debts]) for s in (low, high))
    pledge = all(spread_bps(s, -d, 3.0) <= spread_bps(s, -d, 1.0) for s in (low, high), d in debts)
    @printf "\nSpreads rise with debt: %s; fall with pledged capital: %s\n" rising pledge
    @printf "Leverage rises with recovery: %s (%.3f → %.3f)\n" lev(high) > lev(low) lev(low) lev(high)
end
