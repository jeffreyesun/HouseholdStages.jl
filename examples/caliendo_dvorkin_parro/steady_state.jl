###########################################################################
# Caliendo, Dvorkin and Parro (2019) — steady states and a regional shock  #
###########################################################################

# Wages clear each market's labor demand, w = A·L^(−α), the caller's stand-in for CDP's
# trade equilibrium. The steady state is a damped tâtonnement on employment by market.
# The transition follows a permanent 15% fall in region 1's manufacturing productivity:
# a damped iteration on the whole employment path, each pass solving the worker block
# along the wage path that path implies.

include("model.jl")

using Printf

"The steady state at productivity `A`: damped tâtonnement on employment by market."
function cdp_steady_state(p = cdp_params, A = p.A; damping = 0.05, tol = 1e-10, maxiter = 2000)
    hh = cdp_household(p)
    L  = fill(1 / length(markets(p)), length(markets(p)))
    V  = nothing
    for it in 1:maxiter
        res = solve_steady_state_given_env!(hh, cdp_env(market_wages(L, A, p)); V_init = V)
        V   = res.V
        maximum(abs.(res.Λ .- L)) < tol &&
            return (; hh, L = res.Λ, w = market_wages(res.Λ, A, p), res.V, res.Λ, res.moments, iterations = it)
        L = (1 - damping) .* L .+ damping .* res.Λ
    end
    error("cdp_steady_state: employment did not converge in $maxiter iterations")
end

"""
The transition from `before` to `after` under productivity `A`: employment in period 1 is
predetermined, and the path for periods 2 to T is iterated until the wages it implies reproduce it.
"""
function cdp_transition(before, after, A, p = cdp_params; T = 60, damping = 0.1, tol = 1e-9, maxiter = 1000)
    L_path = [t == 1 ? before.L : after.L for t in 1:T]
    for it in 1:maxiter
        envs = [cdp_env(market_wages(L, A, p)) for L in L_path]
        path = solve_transition_given_env_path!(after.hh, envs; Λ_0 = before.Λ, V_T = after.V)
        gap  = maximum(maximum(abs.(path.Λ_path[t] .- L_path[t])) for t in 2:T)
        gap < tol && return (; L_path, w_path = [e.w for e in envs], path.moments_path, iterations = it)
        for t in 2:T
            L_path[t] = (1 - damping) .* L_path[t] .+ damping .* path.Λ_path[t]
        end
    end
    error("cdp_transition: the employment path did not converge in $maxiter iterations")
end


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    p = cdp_params
    A_new = shocked_productivity(p)
    @time begin
        before = cdp_steady_state(p)
        after  = cdp_steady_state(p, A_new)
        trans  = cdp_transition(before, after, A_new, p)
    end

    k(r, s) = findfirst(==(Symbol(r, :_, s)), markets(p))
    region_pop(mass, r) = sum(mass[k(r, s)] for s in p.sectors)
    for (label, ss) in (("before", before), ("after", after))
        @printf "%-6s: ΣΛ = %.6f  (%d iterations)\n" label sum(ss.Λ) ss.iterations
        @printf "        population r1/r2/r3 = %.4f / %.4f / %.4f   non-employment = %.4f\n" region_pop(ss.moments.market_mass, :r1) region_pop(ss.moments.market_mass, :r2) region_pop(ss.moments.market_mass, :r3) ss.moments.nonemployment
        @printf "        manufacturing r1/r2/r3 = %.4f / %.4f / %.4f   mfg wage r1 = %.4f\n" ss.L[k(:r1, :mfg)] ss.L[k(:r2, :mfg)] ss.L[k(:r3, :mfg)] ss.w[k(:r1, :mfg)]
    end

    println("\nAfter a permanent 15% fall in region 1's manufacturing productivity ($(trans.iterations) path iterations):")
    println("  year   mfg r1    non-emp r1   pop r1    mfg r2    mfg wage r1")
    for t in (1, 2, 3, 5, 10, 20, 40, 60)
        L = trans.L_path[t]
        @printf "  %4d   %.4f   %.4f       %.4f    %.4f    %.4f\n" t L[k(:r1, :mfg)] L[k(:r1, :non)] region_pop(trans.moments_path[t].market_mass, :r1) L[k(:r2, :mfg)] trans.w_path[t][k(:r1, :mfg)]
    end
    gap  = [L[k(:r1, :mfg)] - after.L[k(:r1, :mfg)] for L in trans.L_path]
    half = findfirst(g -> abs(g) <= abs(gap[1]) / 2, gap) - 1
    @printf "  half-life of region 1's manufacturing adjustment = %d years\n" half
end
